#!/usr/bin/env python3
"""Build the patient-safety facts of the atlas ranker (POST /atlas/rank with a `patient` block).

    fetch    data/atlas/safety.json      ONLINE. Per candidate compound of every risk-area pool (data/atlas/compound_names.json):
                                         its RxNorm ingredient, the NLM MED-RT contraindication relations RxClass lists for it
                                         (ci_with a disease, ci_moa a mechanism class, ci_chemclass a drug or chemical class,
                                         ci_pe a physiologic effect), its own classes (FDA SPL / DailyMed / MED-RT has_moa,
                                         has_chemical_structure, has_ingredient), and the CONTRAINDICATIONS and BOXED WARNING
                                         sections of its FDA label (openFDA). The reverse direction: every drug MED-RT lists as
                                         contraindicated with a candidate's own ingredient or class, with that drug's label
                                         sections. The members of every class a relation names, the MeSH descriptors under
                                         every contraindicated disease (headings, entry terms, tree numbers) and the RxNorm
                                         names (ingredient, salt forms, brand names) of every drug a relation can name.
    verify   data/atlas/safety_labels.json   ONLINE. Each curated label record (a lab threshold, an age limit): its quote is in
                                         the named section of the FDA label of its set id, whitespace aside; stamps the record.
    render   atlas_safety_facts.metta, data/atlas/safety_vocabulary.json   OFFLINE and deterministic, from the two snapshots:
                                         the facts the engine matches the patient against, and the tables the request-time
                                         reader resolves the patient's conditions and medications with.
    render --check                       exit 1 if a generated file differs from a fresh build

The rules (which relation counts, which severity a label section gives it, what is dropped and why) are in
pln_chat/core/atlas_safety.py, the one module this builder and the request-time layer share. Nothing here reads a patient.

    python scripts/atlas/build_safety.py fetch  [--cache-dir DIR] [--workers 6]
    python scripts/atlas/build_safety.py verify [--cache-dir DIR]
    python scripts/atlas/build_safety.py render [--check] [--fixture]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT / "pln_chat"))

from core import atlas_safety as sf            # noqa: E402
from core import atlas_sources as src          # noqa: E402

DATA = ROOT / "data" / "atlas"
NAMES = DATA / "compound_names.json"
SNAPSHOT = DATA / "safety.json"
LABELS = DATA / "safety_labels.json"
VOCABULARY = DATA / "safety_vocabulary.json"
TARGET = ROOT / "atlas_safety_facts.metta"

RXNAV = "https://rxnav.nlm.nih.gov/REST"
CI_RELAS = ("ci_with", "ci_moa", "ci_chemclass", "ci_pe")
#: the relations that say what a drug IS (its own classes), and the sources RxClass files them under
OWN_RELAS = {("MEDRT", "has_moa"), ("FDASPL", "has_moa"), ("DAILYMED", "has_moa"), ("FDASPL", "has_chemical_structure"),
             ("DAILYMED", "has_chemical_structure"), ("MEDRT", "has_ingredient")}
LABEL_FIELDS = ("contraindications", "boxed_warning")


def dump(path: Path, data) -> None:
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False, sort_keys=False) + "\n", encoding="utf-8")


def load(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


# ── RxNorm / RxClass ────────────────────────────────────────────────────────────────────────────────────────────

def rx_classes(f: src.Fetcher, name: str) -> list[dict]:
    """Every RxClass relation of the drug of this name, one row per (relaSource, rela, class) for the ingredient (IN) or
    its precise ingredient (PIN): [{source, rela, class_id, class_name, class_type, rxcui, concept, tty}]."""
    got = f.get(f"{RXNAV}/rxclass/class/byDrugName.json", {"drugName": name}) or {}
    rows: dict[tuple, dict] = {}
    for i in ((got.get("rxclassDrugInfoList") or {}).get("rxclassDrugInfo")) or []:
        mc, item = i.get("minConcept") or {}, i.get("rxclassMinConceptItem") or {}
        if mc.get("tty") not in ("IN", "PIN") or not item.get("classId"):
            continue
        key = (i.get("relaSource"), i.get("rela"), item["classId"])
        rows.setdefault(key, {"source": i.get("relaSource"), "rela": i.get("rela"), "class_id": item["classId"],
                              "class_name": item.get("className"), "class_type": item.get("classType"),
                              "rxcui": mc.get("rxcui"), "concept": mc.get("name"), "tty": mc.get("tty")})
    return [rows[k] for k in sorted(rows, key=lambda k: tuple(x or "" for x in k))]


def rx_ingredient(f: src.Fetcher, name: str) -> Optional[dict]:
    """{rxcui, name} of the RxNorm ingredient (IN) this name normalises to (a salt form or a brand gives its ingredient;
    a combination gives None)."""
    got = f.get(f"{RXNAV}/rxcui.json", {"name": name, "search": 2}) or {}
    ids = ((got.get("idGroup") or {}).get("rxnormId")) or []
    for rxcui in ids[:3]:
        rel = f.get(f"{RXNAV}/rxcui/{rxcui}/related.json", {"tty": "IN"}) or {}
        ins = [c for g in ((rel.get("relatedGroup") or {}).get("conceptGroup")) or [] if g.get("tty") == "IN"
               for c in g.get("conceptProperties") or []]
        if len(ins) == 1:
            return {"rxcui": ins[0]["rxcui"], "name": ins[0]["name"]}
    return None


def rx_names(f: src.Fetcher, rxcui: str) -> dict:
    """The RxNorm names of an ingredient: {in: [...], pin: [...], bn: [...]} (brand names include combination brands;
    the vocabulary maps a name to every ingredient it is a name of)."""
    got = f.get(f"{RXNAV}/rxcui/{rxcui}/allrelated.json") or {}
    out = {"in": [], "pin": [], "bn": []}
    for g in ((got.get("allRelatedGroup") or {}).get("conceptGroup")) or []:
        key = {"IN": "in", "PIN": "pin", "BN": "bn"}.get(g.get("tty"))
        if key:
            out[key] = sorted({c["name"] for c in g.get("conceptProperties") or [] if c.get("name")})
    return out


def rx_members(f: src.Fetcher, class_id: str, source: str, rela: str) -> list[dict]:
    """The ingredients RxClass lists in a class under one relation: [{rxcui, name}]."""
    got = f.get(f"{RXNAV}/rxclass/classMembers.json", {"classId": class_id, "relaSource": source, "rela": rela,
                                                         "ttys": "IN"}) or {}
    members = ((got.get("drugMemberGroup") or {}).get("drugMember")) or []
    return sorted(({"rxcui": m["minConcept"]["rxcui"], "name": m["minConcept"]["name"]} for m in members
                   if (m.get("minConcept") or {}).get("rxcui")), key=lambda m: (m["name"], m["rxcui"]))


def rx_exact_ingredient(f: src.Fetcher, name: str) -> Optional[dict]:
    """{rxcui, name} when RxNorm has an ingredient (IN) of exactly this name: a MED-RT chemical "class" that is one drug
    (Clarithromycin, Gemfibrozil), not a structure class (Nitrates, Sulfonamides)."""
    got = f.get(f"{RXNAV}/rxcui.json", {"name": name, "search": 0}) or {}
    for rxcui in ((got.get("idGroup") or {}).get("rxnormId")) or []:
        props = (f.get(f"{RXNAV}/rxcui/{rxcui}/properties.json") or {}).get("properties") or {}
        if props.get("tty") == "IN" and (props.get("name") or "").casefold() == name.casefold():
            return {"rxcui": rxcui, "name": props["name"]}
    return None


# ── openFDA ─────────────────────────────────────────────────────────────────────────────────────────────────────

def fda_label(f: src.Fetcher, name: str) -> Optional[dict]:
    """The contraindications and boxed warning of the FDA label of a single-ingredient product with this generic name:
    {set_id, effective_time, generic, brand, contraindications, boxed_warning}. Of several labels, one whose generic name
    is the name itself, then one with a contraindications section, then the latest; None when openFDA has no label."""
    text = " ".join((name or "").replace('"', " ").split())
    if not text or len(text) > 120:
        return None
    got = f.get(src.OPENFDA_LABEL, {"search": f'openfda.generic_name:"{text}"', "limit": 10}) or {}
    found = []
    for r in got.get("results") or []:
        fda = r.get("openfda") or {}
        generics = [g for g in fda.get("generic_name") or [] if g]
        single = [g for g in generics if text.upper() in g.upper() and not any(s in g.upper() for s in (" AND ", ",", "/", ";"))]
        if not single or not r.get("set_id"):
            continue
        sections = {k: " ".join(r.get(k) or []) for k in LABEL_FIELDS}
        found.append({"set_id": r["set_id"], "effective_time": r.get("effective_time"), "generic": single[0],
                      "brand": (fda.get("brand_name") or [single[0]])[0], **sections})
    if not found:
        return None
    found.sort(key=lambda x: (x["generic"].upper() != text.upper(), not x["contraindications"],
                              -int(x["effective_time"] or 0), x["set_id"]))
    return found[0]


def fda_label_by_set_id(f: src.Fetcher, set_id: str) -> Optional[dict]:
    got = f.get(src.OPENFDA_LABEL, {"search": f'set_id:"{set_id}"', "limit": 1}) or {}
    res = got.get("results") or []
    return res[0] if res else None


# ── MeSH ────────────────────────────────────────────────────────────────────────────────────────────────────────

def mesh_closure(f: src.Fetcher, descriptor_id: str) -> dict:
    """{id: {heading, tree_numbers, terms}} of the descriptor and every descriptor under it, with each one's own terms."""
    rows = src.mesh_descendants(f, descriptor_id)
    out = {r["id"]: {"heading": r["heading"], "tree_numbers": r["tree_numbers"], "terms": []} for r in rows}
    query = ("PREFIX meshv: <http://id.nlm.nih.gov/mesh/vocab#>\nPREFIX mesh: <http://id.nlm.nih.gov/mesh/>\n"
             "SELECT DISTINCT ?d ?label WHERE { ?d meshv:broaderDescriptor* mesh:" + descriptor_id + " . "
             "?d meshv:concept|meshv:preferredConcept ?c . ?c meshv:term|meshv:preferredTerm ?t . ?t meshv:prefLabel ?label }")
    offset = 0
    while True:
        got = f.get(src.MESH_SPARQL, {"query": query, "format": "JSON", "inference": "true", "limit": 1000, "offset": offset}) or {}
        batch = ((got.get("results") or {}).get("bindings")) or []
        for b in batch:
            did = b["d"]["value"].rsplit("/", 1)[-1]
            if did in out:
                out[did]["terms"].append(b["label"]["value"].strip())
        if len(batch) < 1000:
            break
        offset += 1000
    for v in out.values():
        v["terms"] = sorted(set(v["terms"]), key=str.casefold)
    return out


# ── fetch ───────────────────────────────────────────────────────────────────────────────────────────────────────

def _query_names(c: dict) -> list[str]:
    """The names a compound is looked up by, best first: its INN-like names (mixed case, ASCII), shortest first."""
    names = [n for n in c["names"] if n and n.isascii() and not any(ch.isdigit() for ch in n)]
    names.sort(key=lambda n: (n.isupper(), " " in n, len(n), n))
    return list(dict.fromkeys(names))[:6]


def fetch_compound(f: src.Fetcher, c: dict) -> dict:
    out = {"symbol": c["symbol"], "chembl_id": c.get("chembl_id"), "query": None, "ingredient": None, "relations": [],
           "own_classes": [], "label": None}
    for name in _query_names(c):
        ing = rx_ingredient(f, name)
        if ing is None:
            continue
        out["query"], out["ingredient"] = name, ing
        break
    if out["ingredient"] is None:
        return out
    rows = rx_classes(f, out["ingredient"]["name"])
    out["relations"] = [{k: r[k] for k in ("rela", "class_id", "class_name", "class_type")}
                        for r in rows if r["source"] == "MEDRT" and r["rela"] in CI_RELAS]
    out["relations"] = [dict(t) for t in sorted({tuple(sorted(r.items())) for r in out["relations"]})]
    out["own_classes"] = [dict(t) for t in sorted({tuple(sorted({k: r[k] for k in ("source", "rela", "class_id", "class_name",
                                                                                    "class_type")}.items()))
                                                   for r in rows if (r["source"], r["rela"]) in OWN_RELAS})]
    out["label"] = fda_label(f, out["ingredient"]["name"])
    return out


def build_fetch(args) -> int:
    f = src.Fetcher("online", cache_dir=args.cache_dir, timeout_s=60, retries=4)
    compounds = load(NAMES)["compounds"]
    with ThreadPoolExecutor(args.workers) as ex:
        recs = list(ex.map(lambda c: fetch_compound(f, c), compounds))
    print(f"compounds: {len(recs)}, with an RxNorm ingredient {sum(1 for r in recs if r['ingredient'])}, "
          f"with MED-RT contraindications {sum(1 for r in recs if r['relations'])}, "
          f"with an FDA label {sum(1 for r in recs if r['label'])}")

    # the classes the candidates' relations name: a drug (an RxNorm ingredient of the same name) or a class with members
    targets: dict[str, dict] = {}
    for r in recs:
        for rel in r["relations"]:
            if rel["rela"] in ("ci_moa", "ci_chemclass"):
                targets.setdefault(rel["class_id"], {"class_id": rel["class_id"], "name": rel["class_name"],
                                                     "type": rel["class_type"]})
    lock = threading.Lock()

    def resolve_target(t: dict) -> dict:
        t = dict(t)
        if t["type"] == "CHEM":
            t["ingredient"] = rx_exact_ingredient(f, t["name"])
        members: dict[str, dict] = {}
        pairs = ([("MEDRT", "has_moa"), ("FDASPL", "has_moa"), ("DAILYMED", "has_moa")] if t["type"] == "MOA" else
                 [("FDASPL", "has_chemical_structure"), ("DAILYMED", "has_chemical_structure"), ("MEDRT", "has_ingredient")])
        for source, rela in pairs:
            for m in rx_members(f, t["class_id"], source, rela):
                members.setdefault(m["rxcui"], {**m, "via": []})["via"].append(f"{source}:{rela}")
        t["members"] = sorted(members.values(), key=lambda m: (m["name"], m["rxcui"]))
        return t

    with ThreadPoolExecutor(args.workers) as ex:
        classes = sorted(ex.map(resolve_target, targets.values()), key=lambda t: t["class_id"])
    print(f"classes named by a relation: {len(classes)}, members {sum(len(c['members']) for c in classes)}")

    # the reverse direction: drugs MED-RT lists as contraindicated with a candidate's own ingredient or class
    own: dict[str, dict] = {}
    for r in recs:
        for oc in r["own_classes"]:
            if oc["rela"] in ("has_moa", "has_chemical_structure", "has_ingredient"):
                own.setdefault(oc["class_id"], {"class_id": oc["class_id"], "name": oc["class_name"], "type": oc["class_type"]})

    def reverse_of(k: dict) -> list[dict]:
        rela = "ci_moa" if k["type"] == "MOA" else "ci_chemclass"
        return [{"partner": m, "rela": rela, "class_id": k["class_id"], "class_name": k["name"], "class_type": k["type"]}
                for m in rx_members(f, k["class_id"], "MEDRT", rela)]

    with ThreadPoolExecutor(args.workers) as ex:
        reverse_rows = [row for rows in ex.map(reverse_of, own.values()) for row in rows]
    partners: dict[str, dict] = {}
    for row in reverse_rows:
        partners.setdefault(row["partner"]["rxcui"], {"ingredient": row["partner"], "relations": []})["relations"].append(
            {k: row[k] for k in ("rela", "class_id", "class_name", "class_type")})

    def partner_record(p: dict) -> dict:
        rows = rx_classes(f, p["ingredient"]["name"])
        p = dict(p)
        # RxClass lists a class's members TRANSITIVELY (a drug contraindicated with CYP3A inhibitors is listed under
        # "Enzyme Inhibitors"); a reverse relation counts only when it is one of the drug's own MED-RT relations, exactly
        exact = {(x["rela"], x["class_id"]) for x in rows if x["source"] == "MEDRT" and x["rela"] in CI_RELAS}
        listed = sorted({tuple(sorted(x.items())) for x in p["relations"]})
        p["relations"] = [dict(t) for t in listed if (dict(t)["rela"], dict(t)["class_id"]) in exact]
        p["indexed_not_own"] = len(listed) - len(p["relations"])
        p["own_classes"] = [dict(t) for t in sorted({tuple(sorted({k: x[k] for k in ("source", "rela", "class_id", "class_name",
                                                                                       "class_type")}.items()))
                                                     for x in rows if (x["source"], x["rela"]) in OWN_RELAS})]
        p["label"] = fda_label(f, p["ingredient"]["name"])
        return p

    with ThreadPoolExecutor(args.workers) as ex:
        reverse = sorted(ex.map(partner_record, partners.values()), key=lambda p: (p["ingredient"]["name"], p["ingredient"]["rxcui"]))
    indexed_only = sum(p["indexed_not_own"] for p in reverse)
    reverse = [p for p in reverse if p["relations"]]
    print(f"reverse partners: {len(reverse)} with an exact relation ({indexed_only} transitive index hits left out), "
          f"with a label {sum(1 for p in reverse if p['label'])}")

    # the MeSH descriptors under every contraindicated disease
    diseases = sorted({rel["class_id"] for r in recs for rel in r["relations"] if rel["rela"] == "ci_with"})
    mesh: dict[str, dict] = {}
    roots: dict[str, list[str]] = {}

    def closure(d: str) -> tuple[str, dict]:
        return d, mesh_closure(f, d)

    with ThreadPoolExecutor(args.workers) as ex:
        for d, got in ex.map(closure, diseases):
            roots[d] = sorted(got)
            with lock:
                for k, v in got.items():
                    mesh.setdefault(k, v)
    print(f"contraindicated diseases: {len(diseases)}, MeSH descriptors under them: {len(mesh)}")

    # the class terms a label is searched with: a chemical class's MeSH terms (the descriptor alone)
    chem_terms: dict[str, list[str]] = {}
    # (the classes a relation names, forward or reverse; a drug's own descriptor adds nothing its RxNorm names do not)
    chem_ids = sorted({c["class_id"] for c in classes if c["type"] == "CHEM"}
                      | {rel["class_id"] for p in reverse for rel in p["relations"]
                         if rel["class_type"] == "CHEM" and src.MESH_ID_RE.match(rel["class_id"])})
    # MeSH's SPARQL endpoint answered these at under ten a minute on 2026-12-06; with --class-terms cache only the answers
    # already kept are used and the descriptors without one are recorded (`chem_terms_missing`): a class is then searched by
    # its name only, which is the name labels use
    fc = src.Fetcher("cache", cache_dir=args.cache_dir) if args.class_terms == "cache" else f
    missing: list[str] = []

    def terms_of(d: str) -> tuple[str, Optional[list[str]]]:
        try:
            return d, src.mesh_terms(fc, d, closure=False)
        except src.SourceUnavailable:
            return d, None

    with ThreadPoolExecutor(args.workers) as ex:
        for cid, terms in ex.map(terms_of, chem_ids):
            if terms is None:
                missing.append(cid)
            else:
                chem_terms[cid] = terms

    # the RxNorm names of every drug a fact can name
    drugs: dict[str, str] = {}
    for r in recs:
        if r["ingredient"]:
            drugs[r["ingredient"]["rxcui"]] = r["ingredient"]["name"]
    for c in classes:
        if c.get("ingredient"):
            drugs[c["ingredient"]["rxcui"]] = c["ingredient"]["name"]
        for m in c["members"]:
            drugs[m["rxcui"]] = m["name"]
    for p in reverse:
        drugs[p["ingredient"]["rxcui"]] = p["ingredient"]["name"]
    with ThreadPoolExecutor(args.workers) as ex:
        named = dict(ex.map(lambda rx: (rx, rx_names(f, rx)), sorted(drugs)))
    print(f"drugs with RxNorm names: {len(named)}")

    snapshot = {
        "schema": "atlas-safety/1",
        "retrieved": src.today(),
        "sources": {
            "medrt": "NLM MED-RT through RxClass (rxnav.nlm.nih.gov/REST/rxclass): ci_with, ci_moa, ci_chemclass, ci_pe",
            "classes": "RxClass has_moa (MED-RT, FDA SPL, DailyMed), has_chemical_structure (FDA SPL, DailyMed), has_ingredient (MED-RT)",
            "labels": "openFDA drug label API (api.fda.gov/drug/label.json): contraindications, boxed_warning",
            "mesh": "NLM MeSH RDF (id.nlm.nih.gov/mesh/sparql): descriptors, tree numbers, terms",
            "rxnorm": "NLM RxNorm (rxnav.nlm.nih.gov/REST): ingredients, precise ingredients, brand names",
        },
        "compounds": recs,
        "classes": classes,
        "reverse": reverse,
        "mesh_roots": roots,
        "mesh": {k: mesh[k] for k in sorted(mesh)},
        "chem_terms": chem_terms,
        "chem_terms_missing": sorted(missing),
        "drug_names": {k: {"name": drugs[k], **named[k]} for k in sorted(named)},
    }
    dump(SNAPSHOT, snapshot)
    print(f"wrote {SNAPSHOT.relative_to(ROOT)} ({SNAPSHOT.stat().st_size:,} bytes)")
    return 0


# ── verify ──────────────────────────────────────────────────────────────────────────────────────────────────────

def build_verify(args) -> int:
    f = src.Fetcher("online", cache_dir=args.cache_dir, timeout_s=60, retries=4)
    doc = load(LABELS)
    bad = 0
    for rec in doc["records"]:
        lab = rec["label"]
        got = fda_label_by_set_id(f, lab["set_id"])
        text = " ".join(" ".join((got or {}).get(lab["section"]) or []).split())
        found = bool(text) and " ".join(lab["quote"].split()) in text
        rec["verified"] = {"retrieved": src.today(), "quote_in_section": found,
                           "effective_time": (got or {}).get("effective_time")}
        if not found:
            bad += 1
            print(f"NOT FOUND: {rec['id']}: the quote is not in section {lab['section']} of set id {lab['set_id']}")
    dump(LABELS, doc)
    print(f"verified {len(doc['records'])} record(s), {bad} not found")
    return 1 if bad else 0


# ── render ──────────────────────────────────────────────────────────────────────────────────────────────────────

_POOL_RE = re.compile(r"^\(CandidateFor\s+\S+\s+([A-Za-z][A-Za-z0-9_]*)\)", re.M)


def rendered(data_dir: Path, facts_dir: Path) -> tuple[str, str, dict]:
    """(facts text, vocabulary text, stats) of the snapshots in `data_dir` (safety.json, safety_labels.json,
    compound_names.json), for the candidates of the pools in `facts_dir` (its atlas_compounds_*.metta)."""
    snapshot, labels, names = load(data_dir / "safety.json"), load(data_dir / "safety_labels.json"), load(data_dir / "compound_names.json")
    pool = {m.group(1) for f in sorted(facts_dir.glob("atlas_compounds_*.metta")) for m in _POOL_RE.finditer(f.read_text(encoding="utf-8"))}
    built = sf.build_facts(snapshot, labels, pool)
    vocab = json.dumps(sf.vocabulary(snapshot, built, names), indent=1, ensure_ascii=False, sort_keys=True) + "\n"
    return sf.render_facts(built), vocab, built["stats"]


def build_render(args) -> int:
    if args.fixture:
        data_dir = facts_dir = ROOT / "tests" / "fixtures" / "atlas"
        target, vocabulary = facts_dir / TARGET.name, data_dir / VOCABULARY.name
    else:
        data_dir, facts_dir, target, vocabulary = DATA, ROOT, TARGET, VOCABULARY
    text, vocab, stats = rendered(data_dir, facts_dir)
    if args.check:
        same = (target.exists() and target.read_text(encoding="utf-8") == text
                and vocabulary.exists() and vocabulary.read_text(encoding="utf-8") == vocab)
        print("up to date" if same else "a generated file differs from a fresh build")
        return 0 if same else 1
    target.write_text(text, encoding="utf-8")
    vocabulary.write_text(vocab, encoding="utf-8")
    print(f"wrote {target.relative_to(ROOT)} ({text.count(chr(10))} lines, {len(text):,} characters) and "
          f"{vocabulary.relative_to(ROOT)} ({len(vocab):,} characters); {stats}")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fetch", "verify", "render"):
        p = sub.add_parser(name)
        p.add_argument("--cache-dir", default=None, help="keep every source answer here (re-runs then read the cache)")
        if name == "fetch":
            p.add_argument("--workers", type=int, default=6)
            p.add_argument("--class-terms", choices=("online", "cache"), default="online",
                           help="cache: take a chemical class's MeSH terms only from the cache (the endpoint can be slow)")
        if name == "render":
            p.add_argument("--check", action="store_true")
            p.add_argument("--fixture", action="store_true", help="render tests/fixtures/atlas/ (the test KB) instead")
    args = ap.parse_args(argv)
    return {"fetch": build_fetch, "verify": build_verify, "render": build_render}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
