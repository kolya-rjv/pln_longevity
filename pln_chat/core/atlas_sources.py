"""Public data sources of the atlas evidence build: ChEMBL, NLM MeSH, UniProt, Open Targets, ClinicalTrials.gov, PubMed.

One code path for two callers (docs/atlas_pln/CONTRACT.md, "Audit mode" and "Risk areas"):

* the offline pool build (`scripts/atlas/build_risk_pools.py`), which snapshots what it reads into `data/atlas/`;
* the audit path of `POST /atlas/rank` (`core/atlas_audit.py`), which looks a name up at request time when the knowledge
  base does not hold it, and keeps what it read in a cache with the query and the retrieval date.

Nothing here decides a sign or a truth value: these functions return what the source states, shaped like the committed
snapshots (`data/atlas/compounds_cvd.json`), and `core/atlas_evidence.py` applies the contract's rules to it.

Safety. Every request goes to a host of `ALLOWED_HOSTS`, over https, with the caller's text only ever in a query
parameter or a JSON body that httpx encodes; no URL is built from a response. A `Fetcher` has a mode:

    online   fetch on a cache miss (and remember the answer)
    cache    never fetch: a miss raises `SourceUnavailable`
    off      never look anything up: every call raises `SourceUnavailable`

and a time budget for all the lookups of one request (`budget_s`): once spent, the next miss raises `SourceUnavailable`,
so a slow source costs a candidate its on-the-fly evidence, never the request its deadline. No paid API, no key.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

__all__ = [
    "ALLOWED_HOSTS", "SourceUnavailable", "Fetcher", "CHEMBL", "chembl_find_molecule", "chembl_compound", "chembl_targets",
    "chembl_phase4_molecules", "mesh_descendants", "mesh_descriptor", "medrt_uses", "uniprot_genes", "opentargets_pathways",
    "ctgov_outcome_results", "pubmed_abstract", "today", "mesh_terms", "fda_label_indications", "find_term_sentence",
]

CHEMBL = "https://www.ebi.ac.uk/chembl/api/data"
MESH_SPARQL = "https://id.nlm.nih.gov/mesh/sparql"
UNIPROT_SEARCH = "https://rest.uniprot.org/uniprotkb/search"
OPENTARGETS = "https://api.platform.opentargets.org/api/v4/graphql"
CTGOV = "https://clinicaltrials.gov/api/v2/studies"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils"
MESH_LOOKUP = "https://id.nlm.nih.gov/mesh/lookup/descriptor"
RXCLASS = "https://rxnav.nlm.nih.gov/REST/rxclass/class/byDrugName.json"
OPENFDA_LABEL = "https://api.fda.gov/drug/label.json"

#: the only hosts a Fetcher will talk to
ALLOWED_HOSTS = frozenset({"www.ebi.ac.uk", "id.nlm.nih.gov", "rest.uniprot.org", "api.platform.opentargets.org",
                           "clinicaltrials.gov", "eutils.ncbi.nlm.nih.gov", "rxnav.nlm.nih.gov", "api.fda.gov"})
USER_AGENT = "pln-atlas-evidence/1 (public-data client; no contact address configured)"
CHEMBL_ID_RE = re.compile(r"^CHEMBL[0-9]{1,9}\Z")
MESH_ID_RE = re.compile(r"^D[0-9]{6,9}\Z")
NCT_RE = re.compile(r"^NCT[0-9]{8}\Z")
_HOST_RE = re.compile(r"^https://([^/]+)/")


def today() -> str:
    return _dt.date.today().isoformat()


class SourceUnavailable(Exception):
    """A lookup that could not be made: the mode forbids it, the budget is spent, or the source did not answer. It never
    means "the source has nothing": callers report it as a reason, not as an absence of evidence."""


class Fetcher:
    """JSON (or text) over https from the allowed hosts, with a cache and a log of what was read.

    `cache` maps a request key to {"url", "params", "body", "retrieved", "data"}; `cache_dir`, when given, persists each
    entry as <sha256>.json so a later process (or a later request of the same worker) reads it back. `log` lists every
    lookup this Fetcher answered (url, params, retrieved, cached), which the callers copy into their provenance.
    `transport` is an httpx transport (the tests pass `httpx.MockTransport`)."""

    def __init__(self, mode: str = "online", *, cache: Optional[dict] = None, cache_dir: Optional[Path] = None,
                 timeout_s: float = 10.0, budget_s: Optional[float] = None, retries: int = 2,
                 transport: Any = None, clock: Callable[[], float] = time.monotonic) -> None:
        if mode not in ("online", "cache", "off"):
            raise ValueError(f"Fetcher mode must be online, cache or off; got {mode!r}")
        self.mode = mode
        self.cache: dict[str, dict] = cache if cache is not None else {}
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.timeout_s, self.retries, self.transport = timeout_s, retries, transport
        self._clock = clock
        self._deadline = (clock() + budget_s) if budget_s else None
        self._client: Any = None
        self._lock = threading.Lock()
        self.log: list[dict] = []
        self.fetched = 0

    # -- plumbing
    @staticmethod
    def key(method: str, url: str, params: Optional[dict], body: Any) -> str:
        blob = json.dumps([method, url, sorted((params or {}).items()), body], sort_keys=True, default=str)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _client_(self) -> Any:
        if self._client is None:
            import httpx
            self._client = httpx.Client(timeout=self.timeout_s, transport=self.transport, follow_redirects=False,
                                        headers={"User-Agent": USER_AGENT, "Accept": "application/json"})
        return self._client

    def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None

    def remaining_s(self) -> Optional[float]:
        return None if self._deadline is None else self._deadline - self._clock()

    def _read_cache(self, key: str) -> Optional[dict]:
        hit = self.cache.get(key)
        if hit is None and self.cache_dir is not None:
            path = self.cache_dir / f"{key}.json"
            if path.is_file():
                try:
                    hit = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    hit = None
                if hit is not None:
                    self.cache[key] = hit
        return hit

    def _write_cache(self, key: str, entry: dict) -> None:
        self.cache[key] = entry
        if self.cache_dir is not None:
            try:
                self.cache_dir.mkdir(parents=True, exist_ok=True)
                tmp = self.cache_dir / f".{key}.{threading.get_ident()}.tmp"
                tmp.write_text(json.dumps(entry, sort_keys=True), encoding="utf-8")
                tmp.replace(self.cache_dir / f"{key}.json")
            except OSError:
                pass                                   # a read-only or full cache directory never fails a lookup

    def request(self, method: str, url: str, *, params: Optional[dict] = None, body: Any = None, text: bool = False) -> Any:
        """The parsed JSON (or the text) of one request, from the cache when it is there."""
        m = _HOST_RE.match(url)
        if not m or m.group(1) not in ALLOWED_HOSTS:
            raise ValueError(f"not an allowed source: {url!r}")
        key = self.key(method, url, params, body)
        with self._lock:
            hit = self._read_cache(key)
        if hit is not None:
            self.log.append({"url": url, "params": params, "retrieved": hit.get("retrieved"), "cached": True})
            return hit["data"]
        if self.mode != "online":
            raise SourceUnavailable(f"lookups are {'off' if self.mode == 'off' else 'cache-only'} on this server and "
                                    f"{m.group(1)} has no cached answer for this query")
        left = self.remaining_s()
        if left is not None and left <= 0:
            raise SourceUnavailable("the lookup budget of this request is spent")
        import httpx
        last: Optional[Exception] = None
        for attempt in range(self.retries + 1):
            timeout = self.timeout_s if left is None else max(0.5, min(self.timeout_s, self.remaining_s() or 0.5))
            try:
                resp = self._client_().request(method, url, params=params, json=body, timeout=timeout)
                if resp.status_code >= 500 or resp.status_code == 429:
                    raise httpx.HTTPStatusError(f"HTTP {resp.status_code}", request=resp.request, response=resp)
                if resp.status_code == 404 or (resp.status_code == 400 and m.group(1) == "api.fda.gov"):
                    data: Any = None                  # openFDA answers 404 (or 400 for an odd name) when nothing matches
                else:
                    resp.raise_for_status()
                    data = resp.text if text else resp.json()
                entry = {"url": url, "params": params, "body": body, "retrieved": today(), "data": data}
                with self._lock:
                    self._write_cache(key, entry)
                self.fetched += 1
                self.log.append({"url": url, "params": params, "retrieved": entry["retrieved"], "cached": False})
                return data
            except (httpx.HTTPError, ValueError) as exc:
                last = exc
                left = self.remaining_s()
                if left is not None and left <= 0:
                    break
                time.sleep(min(0.4 * (attempt + 1), 2.0))
        raise SourceUnavailable(f"{m.group(1)} did not answer ({type(last).__name__})")

    def get(self, url: str, params: Optional[dict] = None, *, text: bool = False) -> Any:
        return self.request("GET", url, params=params, text=text)

    def post(self, url: str, body: Any) -> Any:
        return self.request("POST", url, body=body)


# ── ChEMBL ──────────────────────────────────────────────────────────────────────────────────────────────────────

_MOLECULE_ONLY = ("molecule_chembl_id,pref_name,max_phase,molecule_type,molecule_hierarchy,withdrawn_flag,molecule_synonyms,"
                  "atc_classifications,therapeutic_flag")


def _molecule_out(m: dict) -> dict:
    hier = m.get("molecule_hierarchy") or {}
    syns = sorted({(s.get("molecule_synonym") or "").strip() for s in m.get("molecule_synonyms") or [] if s.get("molecule_synonym")})
    phase = m.get("max_phase")
    return {"molecule_chembl_id": m.get("molecule_chembl_id"), "pref_name": m.get("pref_name"),
            "max_phase": float(phase) if phase not in (None, "") else None, "molecule_type": m.get("molecule_type"),
            "parent_chembl_id": hier.get("parent_chembl_id") or m.get("molecule_chembl_id"),
            "withdrawn": bool(m.get("withdrawn_flag")), "synonyms": syns,
            "atc": sorted({a for a in m.get("atc_classifications") or [] if a}),
            # ChEMBL: "a drug has a therapeutic application (as opposed to e.g. an imaging agent, additive etc.)"
            "therapeutic": (None if m.get("therapeutic_flag") is None else bool(m.get("therapeutic_flag")))}


def chembl_find_molecule(f: Fetcher, name: str) -> Optional[dict]:
    """The ChEMBL molecule a free-text name denotes, as its PARENT form, or None when ChEMBL knows no such name.

    Tried in order: a ChEMBL id; the preferred name (case-insensitive, exact); a recorded synonym (INN, USAN, trade or
    research name; case-insensitive, exact). No fuzzy match: a name ChEMBL does not record is not guessed. Of several
    hits, the one with the highest clinical phase (ties: the smallest ChEMBL id), then its parent. The result carries
    `matched_by` (chembl_id | pref_name | synonym), `matched_form` (the id the name hit) and the parent's fields."""
    text = " ".join(name.split())
    if not text or len(text) > 200:
        return None
    hits: list[dict] = []
    matched_by = ""
    if CHEMBL_ID_RE.match(text.upper()):
        got = f.get(f"{CHEMBL}/molecule/{text.upper()}.json")
        if got:
            hits, matched_by = [got], "chembl_id"
    if not hits:
        got = f.get(f"{CHEMBL}/molecule.json", {"pref_name__iexact": text, "limit": 20, "only": _MOLECULE_ONLY})
        hits, matched_by = (got or {}).get("molecules") or [], "pref_name"
    if not hits:
        got = f.get(f"{CHEMBL}/molecule.json", {"molecule_synonyms__molecule_synonym__iexact": text, "limit": 20,
                                                "only": _MOLECULE_ONLY})
        hits, matched_by = (got or {}).get("molecules") or [], "synonym"
    if not hits:
        return None

    def rank(m: dict) -> tuple:
        phase = m.get("max_phase")
        num = int(re.sub(r"\D", "", m.get("molecule_chembl_id") or "0") or 0)
        return (-(float(phase) if phase not in (None, "") else -1.0), num)

    hit = _molecule_out(sorted(hits, key=rank)[0])
    parent = hit
    if hit["parent_chembl_id"] != hit["molecule_chembl_id"]:
        got = f.get(f"{CHEMBL}/molecule/{hit['parent_chembl_id']}.json")
        if got:
            parent = _molecule_out(got)
    return {**parent, "matched_by": matched_by, "matched_form": hit["molecule_chembl_id"], "matched_name": hit["pref_name"]}


def chembl_compound(f: Fetcher, parent_id: str) -> dict:
    """The compound record the evidence rules read, shaped like `data/atlas/compounds_cvd.json`'s `chembl` entries: the
    parent molecule, its salt and other forms, the mechanisms of action of every form, and every drug indication."""
    if not CHEMBL_ID_RE.match(parent_id):
        raise ValueError(f"not a ChEMBL id: {parent_id!r}")
    mol = f.get(f"{CHEMBL}/molecule/{parent_id}.json") or {}
    base = _molecule_out(mol) if mol else {"molecule_chembl_id": parent_id, "pref_name": None, "max_phase": None,
                                           "molecule_type": None, "synonyms": [], "withdrawn": False, "atc": [],
                                           "therapeutic": None}
    forms_raw = (f.get(f"{CHEMBL}/molecule_form.json", {"parent_chembl_id": parent_id, "limit": 100}) or {}).get("molecule_forms") or []
    forms = sorted({parent_id} | {x.get("molecule_chembl_id") for x in forms_raw if x.get("molecule_chembl_id")})
    form_names: dict[str, dict] = {}
    others = [x for x in forms if x != parent_id]
    for i in range(0, len(others), 40):
        got = f.get(f"{CHEMBL}/molecule.json", {"molecule_chembl_id__in": ",".join(others[i:i + 40]), "limit": 100,
                                                "only": _MOLECULE_ONLY}) or {}
        for m in got.get("molecules") or []:
            out = _molecule_out(m)
            form_names[out["molecule_chembl_id"]] = {"pref_name": out["pref_name"], "synonyms": out["synonyms"]}
    mechanisms: list[dict] = []
    for i in range(0, len(forms), 40):
        got = f.get(f"{CHEMBL}/mechanism.json", {"molecule_chembl_id__in": ",".join(forms[i:i + 40]), "limit": 200}) or {}
        for m in got.get("mechanisms") or []:
            mechanisms.append({k: m.get(k) for k in ("action_type", "direct_interaction", "disease_efficacy", "max_phase", "mec_id",
                                                     "mechanism_of_action", "molecule_chembl_id", "parent_molecule_chembl_id",
                                                     "target_chembl_id")})
    ind = f.get(f"{CHEMBL}/drug_indication.json", {
        "parent_molecule_chembl_id": parent_id, "limit": 1000,
        "only": "drugind_id,mesh_id,mesh_heading,efo_id,efo_term,max_phase_for_ind"}) or {}
    indications = [{k: x.get(k) for k in ("drugind_id", "efo_id", "efo_term", "max_phase_for_ind", "mesh_heading", "mesh_id")}
                   for x in ind.get("drug_indications") or []]
    return {"chembl_pref_name": base["pref_name"], "molecule_chembl_id": parent_id, "max_phase": base["max_phase"],
            "molecule_type": base["molecule_type"], "withdrawn": base["withdrawn"], "synonyms": base["synonyms"],
            "atc": base["atc"], "therapeutic": base["therapeutic"],
            "forms": forms, "form_names": form_names,
            "mechanisms": sorted(mechanisms, key=lambda m: (m.get("mec_id") or 0)),
            "indications": sorted(indications, key=lambda x: (x.get("drugind_id") or 0))}


def chembl_targets(f: Fetcher, target_ids: Iterable[str]) -> dict[str, dict]:
    """{target id: {pref_name, organism, target_type, components: [{accession, hgnc_symbol}]}} for ChEMBL targets; the
    HGNC symbol of each protein component is UniProt's primary gene name (`uniprot_genes`), as in the committed snapshot."""
    ids = sorted({t for t in target_ids if t and CHEMBL_ID_RE.match(t)})
    out: dict[str, dict] = {}
    for i in range(0, len(ids), 30):
        got = f.get(f"{CHEMBL}/target.json", {"target_chembl_id__in": ",".join(ids[i:i + 30]), "limit": 100}) or {}
        for t in got.get("targets") or []:
            comps = [{"accession": c.get("accession"), "hgnc_symbol": None} for c in t.get("target_components") or []
                     if c.get("accession")]
            out[t["target_chembl_id"]] = {"pref_name": t.get("pref_name"), "organism": t.get("organism"),
                                          "target_type": t.get("target_type"), "components": comps}
    genes = uniprot_genes(f, [c["accession"] for t in out.values() if t.get("organism") == "Homo sapiens" for c in t["components"]])
    for t in out.values():
        for c in t["components"]:
            c["hgnc_symbol"] = genes.get(c["accession"])
    return out


def chembl_phase4_molecules(f: Fetcher, mesh_ids: Sequence[str]) -> dict[str, list[dict]]:
    """{parent ChEMBL id: its phase-4 indications among `mesh_ids`}: the molecules ChEMBL files as approved (max phase 4
    for the indication) for any of those MeSH descriptors."""
    out: dict[str, list[dict]] = {}
    ids = sorted({m for m in mesh_ids if MESH_ID_RE.match(m)})
    for i in range(0, len(ids), 25):
        offset = 0
        while True:
            got = f.get(f"{CHEMBL}/drug_indication.json", {
                "mesh_id__in": ",".join(ids[i:i + 25]), "max_phase_for_ind": 4, "limit": 1000, "offset": offset,
                "only": "drugind_id,parent_molecule_chembl_id,mesh_id,mesh_heading,max_phase_for_ind"}) or {}
            rows = got.get("drug_indications") or []
            for x in rows:
                if x.get("parent_molecule_chembl_id"):
                    out.setdefault(x["parent_molecule_chembl_id"], []).append(
                        {"drugind_id": x.get("drugind_id"), "mesh_id": x.get("mesh_id"), "mesh_heading": x.get("mesh_heading")})
            if not (got.get("page_meta") or {}).get("next") or not rows:
                break
            offset += len(rows)
    return {k: sorted(v, key=lambda x: (x["mesh_id"] or "", x["drugind_id"] or 0)) for k, v in sorted(out.items())}


# ── MeSH, UniProt, Open Targets ─────────────────────────────────────────────────────────────────────────────────

def mesh_descendants(f: Fetcher, descriptor_id: str, *, closure: bool = True) -> list[dict]:
    """The MeSH descriptor and every descriptor under it (NLM's `broaderDescriptor` closure; the descriptor alone with
    `closure=False`), each with its heading and tree numbers: [{id, heading, tree_numbers}], sorted by id."""
    if not MESH_ID_RE.match(descriptor_id):
        raise ValueError(f"not a MeSH descriptor id: {descriptor_id!r}")
    query = ("PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#>\nPREFIX mesh: <http://id.nlm.nih.gov/mesh/>\n"
             "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
             "SELECT DISTINCT ?d ?label ?tn WHERE { " + _scope(descriptor_id, closure) +
             "?d rdfs:label ?label . ?d meshv:treeNumber ?t . ?t rdfs:label ?tn } ORDER BY ?d ?tn")
    rows: list[dict] = []
    offset = 0
    while True:
        got = f.get(MESH_SPARQL, {"query": query, "format": "JSON", "inference": "true", "limit": 1000, "offset": offset}) or {}
        batch = ((got.get("results") or {}).get("bindings")) or []
        rows += batch
        if len(batch) < 1000:
            break
        offset += 1000
    out: dict[str, dict] = {}
    for b in rows:
        did = b["d"]["value"].rsplit("/", 1)[-1]
        entry = out.setdefault(did, {"id": did, "heading": b["label"]["value"], "tree_numbers": []})
        if b["tn"]["value"] not in entry["tree_numbers"]:
            entry["tree_numbers"].append(b["tn"]["value"])
    return [dict(v, tree_numbers=sorted(v["tree_numbers"])) for _, v in sorted(out.items())]


def _scope(descriptor_id: str, closure: bool) -> str:
    return (f"?d meshv:broaderDescriptor* mesh:{descriptor_id} . " if closure
            else f"VALUES ?d {{ mesh:{descriptor_id} }} ")


def mesh_terms(f: Fetcher, descriptor_id: str, *, closure: bool = True) -> list[str]:
    """Every term MeSH records for the descriptor and the descriptors under it (preferred and entry terms), lower-cased:
    the vocabulary a label's indications section is searched with ("stroke", "strokes", "cerebrovascular accident")."""
    if not MESH_ID_RE.match(descriptor_id):
        raise ValueError(f"not a MeSH descriptor id: {descriptor_id!r}")
    query = ("PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#>\nPREFIX mesh: <http://id.nlm.nih.gov/mesh/>\n"
             "PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>\n"
             "SELECT DISTINCT ?label WHERE { " + _scope(descriptor_id, closure) +
             "?d meshv:concept|meshv:preferredConcept ?c . ?c meshv:term|meshv:preferredTerm ?t . ?t meshv:prefLabel ?label }")
    out: set[str] = set()
    offset = 0
    while True:
        got = f.get(MESH_SPARQL, {"query": query, "format": "JSON", "inference": "true", "limit": 1000, "offset": offset}) or {}
        batch = ((got.get("results") or {}).get("bindings")) or []
        out.update(b["label"]["value"].strip().lower() for b in batch)
        if len(batch) < 1000:
            break
        offset += 1000
    return sorted(out)


def _singular(text: str) -> str:
    """Lower case, every non-alphanumeric a space, a trailing "s" dropped from each word: "Chronic Kidney Diseases" and
    "chronic kidney disease" compare equal (MeSH lists many entry terms in the plural only)."""
    words = "".join(ch if ch.isalnum() else " " for ch in text.lower()).split()
    return " ".join(w[:-1] if len(w) > 3 and w.endswith("s") else w for w in words)


def find_term_sentence(text: str, terms: Sequence[str], exclude_terms: Sequence[str] = ()) -> Optional[dict]:
    """The first sentence of `text` that names one of `terms` as whole words (singular and plural alike) with no negation
    ("not", "no", "never", "without") before the term, as {"term", "sentence"}; None when there is none. Terms shorter
    than five characters are not searched (an acronym such as "MI" matches too much). A term that follows a negation is
    skipped rather than read: it may be a limitation of use ("not indicated for ..."). `exclude_terms` (the vocabulary of the subtrees a risk area leaves out) are taken out of a
    sentence first, longest first, so "pulmonary arterial hypertension" is not read as "hypertension"."""
    usable = sorted({_singular(t) for t in terms if len(t) >= 5}, key=lambda t: (-len(t), t))
    usable = [t for t in usable if len(t) >= 5]
    masked = sorted({_singular(t) for t in exclude_terms if len(t) >= 5}, key=lambda t: (-len(t), t))
    if not usable or not text:
        return None
    for raw in re.split(r"(?<=[.;:])\s+|\s+[\u2022*]\s+|\n+", text):
        sentence = " ".join(raw.split())
        if not sentence:
            continue
        low = f" {_singular(sentence)} "
        for term in masked:
            low = low.replace(f" {term} ", " | ")
        for term in usable:
            at = low.find(f" {term} ")
            if at < 0:
                continue
            if re.search(r" (not|no|never|without) ", low[:at + 1]):
                continue                           # negated before the term: "not indicated for ..." is not read
            return {"term": term, "sentence": sentence[:600]}
    return None


def fda_label_indications(f: Fetcher, names: Sequence[str], *, limit: int = 20) -> list[dict]:
    """The `indications_and_usage` text of the FDA labels of a single-ingredient product with this generic name (openFDA):
    [{set_id, brand, generic, effective_time, text}], the names tried in order until one has a label. A combination
    product's label is left out (its indications belong to the combination)."""
    for name in names:
        text = " ".join((name or "").replace('"', " ").split())
        if not text or len(text) > 120:
            continue
        got = f.get(OPENFDA_LABEL, {"search": f'openfda.generic_name:"{text}"', "limit": limit}) or {}
        out: list[dict] = []
        for r in got.get("results") or []:
            fda = r.get("openfda") or {}
            generics = [g for g in fda.get("generic_name") or [] if g]
            single = [g for g in generics if text.upper() in g.upper()
                      and not any(sep in g.upper() for sep in (" AND ", ",", "/", ";"))]
            ind = " ".join(r.get("indications_and_usage") or [])
            if not single or not ind or not r.get("set_id"):
                continue
            out.append({"set_id": r["set_id"], "brand": (fda.get("brand_name") or [single[0]])[0], "generic": single[0],
                        "effective_time": r.get("effective_time"), "text": ind,
                        "pharm_class_epc": sorted(fda.get("pharm_class_epc") or [])})
        if out:
            return sorted(out, key=lambda x: (x["generic"].upper() != text.upper(), -(int(x["effective_time"] or 0)), x["set_id"]))
    return []


def mesh_descriptor(f: Fetcher, heading: str) -> Optional[dict]:
    """{id, heading} of the MeSH descriptor with exactly this heading, or None."""
    got = f.get(MESH_LOOKUP, {"label": heading, "match": "exact", "limit": 5}) or []
    for r in got:
        if (r.get("label") or "").casefold() == heading.casefold():
            return {"id": r["resource"].rsplit("/", 1)[-1], "heading": r["label"]}
    return None


def medrt_uses(f: Fetcher, names: Sequence[str]) -> dict:
    """What NLM MED-RT (through RxClass) says the drug may treat or prevent: {"name": the name RxClass knew, "uses":
    [{rela, mesh_id, name}]}. The names are tried in order (the preferred name, then synonyms) until one is known to
    RxNorm; "uses" is empty when none is, or when MED-RT lists no such relation."""
    for name in names:
        text = " ".join((name or "").split())
        if not text or len(text) > 120:
            continue
        got = f.get(RXCLASS, {"drugName": text, "relaSource": "MEDRT", "relas": "may_treat may_prevent"}) or {}
        items = ((got.get("rxclassDrugInfoList") or {}).get("rxclassDrugInfo")) or []
        uses = sorted({(i.get("rela"), i["rxclassMinConceptItem"].get("classId"), i["rxclassMinConceptItem"].get("className"))
                       for i in items if i.get("rxclassMinConceptItem") and i.get("rela") in ("may_treat", "may_prevent")})
        if uses:
            return {"name": text, "uses": [{"rela": r, "mesh_id": m, "name": n} for r, m, n in uses]}
    return {"name": None, "uses": []}


_ACCESSION_RE = re.compile(r"^[A-Z0-9]{6,10}\Z")


def uniprot_genes(f: Fetcher, accessions: Iterable[str]) -> dict[str, str]:
    """{UniProt accession: primary gene name} (the HGNC symbol of a human entry)."""
    accs = sorted({a for a in accessions if a and _ACCESSION_RE.match(a)})
    out: dict[str, str] = {}
    for i in range(0, len(accs), 40):
        got = f.get(UNIPROT_SEARCH, {"query": " OR ".join(f"accession:{a}" for a in accs[i:i + 40]),
                                     "fields": "accession,gene_primary", "format": "json", "size": 100}) or {}
        for r in got.get("results") or []:
            names = [g.get("geneName", {}).get("value") for g in r.get("genes") or [] if g.get("geneName")]
            if names and names[0]:
                out[r.get("primaryAccession")] = names[0]
    return out


_GENE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.\-]{0,30}\Z")


def opentargets_pathways(f: Fetcher, symbols: Iterable[str]) -> dict[str, dict]:
    """{HGNC symbol: {ensembl_id, pathways: [{pathwayId, pathway, topLevelTerm}], go_ids: [...]}} from the Open Targets
    Platform (Reactome pathways and GO biological-process ids per target), as the committed snapshot's `genes`."""
    syms = sorted({s for s in symbols if s and _GENE_RE.match(s)})
    out: dict[str, dict] = {}
    if not syms:
        return out
    mapped = f.post(OPENTARGETS, {"query": "query($terms: [String!]!) { mapIds(queryTerms: $terms, entityNames: [\"target\"]) "
                                           "{ mappings { term hits { id name entity } } } }",
                                  "variables": {"terms": syms}}) or {}
    ids: dict[str, str] = {}
    for m in (((mapped.get("data") or {}).get("mapIds") or {}).get("mappings")) or []:
        hit = next((h for h in m.get("hits") or [] if h.get("entity") == "target" and (h.get("name") or "").upper() == m["term"].upper()), None)
        if hit:
            ids[m["term"]] = hit["id"]
    if not ids:
        return out
    got = f.post(OPENTARGETS, {"query": "query($ids: [String!]!) { targets(ensemblIds: $ids) { id approvedSymbol "
                                        "pathways { pathwayId pathway topLevelTerm } geneOntology { term { id } aspect } } }",
                               "variables": {"ids": sorted(set(ids.values()))}}) or {}
    by_id = {t["id"]: t for t in ((got.get("data") or {}).get("targets")) or []}
    for sym, eid in ids.items():
        t = by_id.get(eid)
        if not t:
            continue
        out[sym] = {"ensembl_id": eid,
                    "pathways": sorted(({"pathwayId": p.get("pathwayId"), "pathway": p.get("pathway"),
                                         "topLevelTerm": p.get("topLevelTerm")} for p in t.get("pathways") or []),
                                       key=lambda p: p["pathwayId"] or ""),
                    "go_ids": sorted({g["term"]["id"] for g in t.get("geneOntology") or [] if g.get("aspect") == "P" and g.get("term")})}
    return out


# ── ClinicalTrials.gov ──────────────────────────────────────────────────────────────────────────────────────────

_CT_FIELDS = ("protocolSection.identificationModule.nctId|protocolSection.identificationModule.briefTitle|"
              "protocolSection.identificationModule.acronym|protocolSection.statusModule.overallStatus|"
              "protocolSection.designModule|protocolSection.armsInterventionsModule|protocolSection.referencesModule|"
              "protocolSection.conditionsModule|resultsSection.outcomeMeasuresModule|derivedSection.conditionBrowseModule|"
              "hasResults")
#: analysis parameter types read as a ratio of risks (the contract's "hazard ratio or relative risk"); an odds ratio or a
#: difference is not one
RATIO_PARAM_TYPES = {"hazard ratio (hr)": "hazard ratio", "hazard ratio, log": None, "risk ratio (rr)": "risk ratio",
                     "risk ratio, log": None}


def _num(x: Any) -> Optional[float]:
    try:
        v = float(str(x).strip().replace(",", ""))
    except (TypeError, ValueError):
        return None
    return v if v == v else None


def ctgov_outcome_results(f: Fetcher, intervention: str, condition: str, *, page_size: int = 25) -> list[dict]:
    """Registered primary-outcome ratios of completed, randomized, placebo-controlled phase 3/4 trials of `intervention`
    in `condition`, as ClinicalTrials.gov records them (structured results; no free text is read).

    One entry per (trial, primary outcome, analysis) that has all of: study type INTERVENTIONAL, allocation RANDOMIZED,
    phase 3 or 4 (or 2/3), status COMPLETED, posted results; an EXPERIMENTAL or ACTIVE_COMPARATOR arm whose interventions
    name the candidate and a PLACEBO_COMPARATOR arm; a PRIMARY outcome measure with an analysis of exactly two result
    groups (one titled with the candidate's name, the other with "placebo"), a parameter type of hazard ratio or risk
    ratio, a numeric estimate and a two-sided 95% interval that holds it. Each entry carries the trial's condition MeSH
    ids (the registry's own indexing, with ancestors), which the caller matches against the disease's descriptor set.
    Nothing here says which direction is benefit: the registry does not record it."""
    name = " ".join(intervention.split())
    if not name or not condition:
        return []
    got = f.get(CTGOV, {"query.intr": name, "query.cond": condition, "filter.overallStatus": "COMPLETED",
                        "aggFilters": "results:with", "pageSize": page_size, "fields": _CT_FIELDS, "format": "json"}) or {}
    out: list[dict] = []
    low = name.casefold()
    for s in got.get("studies") or []:
        prot = s.get("protocolSection") or {}
        design = prot.get("designModule") or {}
        phases = set(design.get("phases") or [])
        if design.get("studyType") != "INTERVENTIONAL" or (design.get("designInfo") or {}).get("allocation") != "RANDOMIZED":
            continue
        if not phases & {"PHASE3", "PHASE4"}:
            continue
        arms = (prot.get("armsInterventionsModule") or {}).get("armGroups") or []
        placebo = [a for a in arms if a.get("type") == "PLACEBO_COMPARATOR"]
        drug_arms = [a for a in arms if a.get("type") in ("EXPERIMENTAL", "ACTIVE_COMPARATOR")
                     and any(low in (n or "").casefold() for n in a.get("interventionNames") or [])]
        if not placebo or not drug_arms:
            continue
        nct = (prot.get("identificationModule") or {}).get("nctId")
        if not nct or not NCT_RE.match(nct):
            continue
        browse = (s.get("derivedSection") or {}).get("conditionBrowseModule") or {}
        mesh_ids = sorted({m.get("id") for m in (browse.get("meshes") or []) if m.get("id")})
        ancestors = sorted({m.get("id") for m in (browse.get("ancestors") or []) if m.get("id")})
        refs = [r.get("pmid") for r in (prot.get("referencesModule") or {}).get("references") or []
                if r.get("type") == "RESULT" and r.get("pmid")]
        for om in ((s.get("resultsSection") or {}).get("outcomeMeasuresModule") or {}).get("outcomeMeasures") or []:
            if om.get("type") != "PRIMARY":
                continue
            groups = {g.get("id"): (g.get("title") or "") for g in om.get("groups") or []}
            for an in om.get("analyses") or []:
                measure = RATIO_PARAM_TYPES.get((an.get("paramType") or "").strip().casefold())
                gids = an.get("groupIds") or []
                if not measure or len(gids) != 2:
                    continue
                titles = [groups.get(g, "") for g in gids]
                is_placebo = ["placebo" in t.casefold() for t in titles]
                is_drug = [low in t.casefold() and "placebo" not in t.casefold() for t in titles]
                if not (sum(is_placebo) == 1 and sum(is_drug) == 1):
                    continue
                ratio, lo, hi = _num(an.get("paramValue")), _num(an.get("ciLowerLimit")), _num(an.get("ciUpperLimit"))
                level = _num(an.get("ciPctValue"))
                sides = (an.get("ciNumSides") or "TWO_SIDED").upper()
                if ratio is None or lo is None or hi is None or not (0 < lo <= ratio <= hi) or level != 95.0 or sides != "TWO_SIDED":
                    continue
                out.append({"nct": nct, "title": (prot.get("identificationModule") or {}).get("briefTitle"),
                            "acronym": (prot.get("identificationModule") or {}).get("acronym"),
                            "phases": sorted(phases), "enrollment": (design.get("enrollmentInfo") or {}).get("count"),
                            "outcome": om.get("title"), "measure": measure, "ratio": ratio, "ci95": [lo, hi],
                            "groups": titles, "condition_mesh_ids": mesh_ids, "condition_mesh_ancestors": ancestors,
                            "result_pmids": sorted(set(refs)), "non_inferiority": an.get("nonInferiorityType")})
    return sorted(out, key=lambda r: (-(r["enrollment"] or 0), r["nct"], r["outcome"] or "", r["ratio"]))


# ── PubMed ──────────────────────────────────────────────────────────────────────────────────────────────────────

def pubmed_abstract(f: Fetcher, pmid: str) -> str:
    """The plain-text PubMed record (title, authors, abstract) of one PMID, whitespace kept as served. Used by the pool
    build to check that a curated quote is in the abstract; never at request time."""
    if not re.match(r"^[0-9]{1,9}\Z", str(pmid)):
        raise ValueError(f"not a PMID: {pmid!r}")
    return f.get(f"{EUTILS}/efetch.fcgi", {"db": "pubmed", "id": str(pmid), "rettype": "abstract", "retmode": "text"},
                 text=True) or ""
