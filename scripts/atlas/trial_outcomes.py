#!/usr/bin/env python3
"""Trial outcomes drawn from ClinicalTrials.gov by one rule (docs/atlas_pln/eval/TRIAL_OUTCOMES.md, item D1).

The rule is Part 1 of that page and was committed before any trial was screened. This script does the parts of it that
are mechanical. It never decides whether a trial is included and never reads a result: the trials were read by a model
(the standing rule of this repository: free text is read by the model, never by regular expressions).

    draw      the registry search of one scope -> a local snapshot (git-ignored)
    fetch     the full registry record and the linked PubMed abstracts of the trials the first pass kept
    check     generic checks of data/atlas/trial_outcomes.json against the snapshot and the knowledge base
    render    Part 2 of the page, every figure generated from data/atlas/trial_outcomes.json

    python scripts/atlas/trial_outcomes.py draw --scope 1
    python scripts/atlas/trial_outcomes.py fetch
    python scripts/atlas/trial_outcomes.py check [--offline]
    python scripts/atlas/trial_outcomes.py render [--check]

Requests to the registry carry compound names, condition terms and registry ids; requests to PubMed carry PMIDs.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DATA = ROOT / "data" / "atlas" / "trial_outcomes.json"
DOC = ROOT / "docs" / "atlas_pln" / "eval" / "TRIAL_OUTCOMES.md"
NAMES = ROOT / "data" / "atlas" / "compound_names.json"
AREAS = ROOT / "data" / "atlas" / "risk_areas.json"
#: the registry snapshot, the full records and the abstracts; git-ignored (`.cache`), rebuilt by `draw` and `fetch`
CACHE = ROOT / "data" / "atlas" / ".cache" / "trial_outcomes"

SCHEMA = "atlas-trial-outcomes/1"
REGISTRY = "https://clinicaltrials.gov/api/v2"
USER_AGENT = "pln-atlas-evidence/1 (public-data client; no contact address configured)"

#: the scopes of the rule, in the order they are drawn
SCOPES: dict[int, tuple[str, tuple[str, ...]]] = {
    1: ("Cardiovascular", ("CardiovascularDisease", "CoronaryHeartDisease", "AcuteMyocardialInfarction", "Angina",
                           "CongestiveHeartFailure", "PeripheralArterialDisease", "Stroke", "Hypertension",
                           "Hypercholesterolemia", "Hyperlipidemia")),
    2: ("Metabolic and kidney", ("DiabetesMellitus", "DiabeticComplications", "DiabeticPeripheralNeuropathy",
                                 "DiabeticRetinopathy", "DiabeticFootUlcer", "Obesity", "ChronicKidneyDisease")),
    3: ("Cognition", ("CognitiveImpairment", "AlzheimersDisease")),
    4: ("Bone and falls", ("Osteoporosis", "Fracture", "HipFracture", "SpineFracture", "WristFracture", "Falls")),
    5: ("Lung", ("ChronicLungDisease", "Asthma", "Emphysema", "ChronicBronchitis", "Pneumonia")),
    6: ("The rest", ("Arthritis", "Anemia", "ThyroidDisease", "VisualImpairment", "ChronicLiverDisease", "Cancer")),
}

#: the structured conditions of the draw (the rule's table)
ADVANCED = ("AREA[StudyType]INTERVENTIONAL AND AREA[DesignAllocation]RANDOMIZED AND AREA[Phase]PHASE3 AND "
            "(AREA[HasResults]true OR AREA[ReferenceType]RESULT OR AREA[ReferenceType]DERIVED)")
STATUSES = "COMPLETED,TERMINATED"
NAMES_PER_REQUEST = 20
#: a name the registry's query parser accepts: letters, digits, spaces, dots and hyphens
_PLAIN_NAME = re.compile(r"^[A-Za-z0-9][A-Za-z0-9 .\-]*$")
#: what the first pass reads of a record (no result is among them)
DRAW_FIELDS = ("NCTId,BriefTitle,OfficialTitle,Acronym,OverallStatus,WhyStopped,Phase,EnrollmentCount,StartDate,"
               "PrimaryCompletionDate,Condition,DesignAllocation,DesignInterventionModel,DesignMasking,"
               "DesignPrimaryPurpose,ArmGroupLabel,ArmGroupType,ArmGroupDescription,ArmGroupInterventionName,"
               "InterventionType,InterventionName,InterventionDescription,PrimaryOutcomeMeasure,"
               "PrimaryOutcomeDescription,PrimaryOutcomeTimeFrame,HasResults,ReferencePMID,ReferenceType")
LINKED_TYPES = ("RESULT", "DERIVED")


# ── the universe ─────────────────────────────────────────────────────────────────────────────────────────────────

def universe() -> tuple[list[str], dict[str, list[str]]]:
    """(the pool compounds, {disease: its pool}) as the knowledge base lists them (`CandidateFor`)."""
    from scripts.atlas.eval import backtest as bt
    kb = bt.Kb.load()
    return sorted(kb.compounds), {d: sorted(pool) for d, pool in sorted(kb.pools.items())}


def search_names(symbol: str, table: Optional[dict] = None) -> list[str]:
    """The names a compound is searched by: its `names` and `salt_form_names` in the name table, the symbol left out,
    those the registry's parser accepts, each once (case ignored)."""
    if table is None:
        table = {c["symbol"]: c for c in json.loads(NAMES.read_text(encoding="utf-8"))["compounds"]}
    entry = table.get(symbol)
    if entry is None:
        return []
    seen: dict[str, str] = {}
    for name in list(entry.get("names") or ()) + list(entry.get("salt_form_names") or ()):
        if name != symbol and _PLAIN_NAME.match(name):
            seen.setdefault(name.lower(), name)
    return list(seen.values())


def scope_terms(scope: int) -> list[str]:
    """The condition terms of a scope: each of its areas' `trial_condition` and `alis_mesh_headings`, each once."""
    areas = {a["symbol"]: a for a in json.loads(AREAS.read_text(encoding="utf-8"))["areas"]}
    out: dict[str, None] = {}
    for symbol in SCOPES[scope][1]:
        area = areas[symbol]
        for term in [area.get("trial_condition")] + list(area.get("alis_mesh_headings") or ()):
            if term:
                out.setdefault(term)
    return list(out)


def _quoted(terms: Iterable[str]) -> str:
    return " OR ".join('"' + t.replace('"', "") + '"' for t in terms)


def scope_expression(scope: int) -> str:
    terms = _quoted(scope_terms(scope))
    return f"AREA[ConditionSearch]({terms}) OR AREA[OutcomeSearch]({terms})"


# ── the registry ─────────────────────────────────────────────────────────────────────────────────────────────────

def _client():
    import httpx
    return httpx.Client(timeout=90, headers={"User-Agent": USER_AGENT})


def _get(client, path: str, params: Optional[dict] = None) -> dict:
    import httpx
    for attempt in range(5):
        try:
            resp = client.get(f"{REGISTRY}/{path}", params=params)
            if resp.status_code == 400:
                raise ValueError(f"the registry refused the request: {resp.text[:300]}")
            resp.raise_for_status()
            return resp.json()
        except httpx.HTTPError:
            if attempt == 4:
                raise
            time.sleep(2.0 * (attempt + 1))
    raise AssertionError("unreachable")


def search(client, names: Sequence[str], scope: int) -> dict[str, dict]:
    """{NCT id: the record's draw fields} of one compound's search in one scope (every page of every name chunk)."""
    out: dict[str, dict] = {}
    for i in range(0, len(names), NAMES_PER_REQUEST):
        token = None
        while True:
            params = {"query.intr": _quoted(names[i:i + NAMES_PER_REQUEST]), "query.term": scope_expression(scope),
                      "filter.overallStatus": STATUSES, "filter.advanced": ADVANCED, "pageSize": "200",
                      "fields": DRAW_FIELDS}
            if token:
                params["pageToken"] = token
            answer = _get(client, "studies", params)
            for study in answer.get("studies") or ():
                out[study["protocolSection"]["identificationModule"]["nctId"]] = study
            token = answer.get("nextPageToken")
            if not token:
                break
    return out


def snapshot_path(scope: int) -> Path:
    return CACHE / f"draw_scope{scope}.json"


def cmd_draw(args) -> int:
    compounds, _ = universe()
    table = {c["symbol"]: c for c in json.loads(NAMES.read_text(encoding="utf-8"))["compounds"]}
    with _client() as client:
        version = _get(client, "version")

        def one(symbol: str) -> tuple[str, list[str], dict[str, dict]]:
            names = search_names(symbol, table)
            return symbol, names, (search(client, names, args.scope) if names else {})

        trials: dict[str, dict] = {}
        matched: dict[str, dict] = {}
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for n, (symbol, names, found) in enumerate(pool.map(one, compounds), 1):
                matched[symbol] = {"names": names, "trials": sorted(found)}
                trials.update(found)
                if n % 40 == 0 or n == len(compounds):
                    print(f"{n} of {len(compounds)} compounds searched; {len(trials)} distinct trials", flush=True)
    snapshot = {"schema": SCHEMA + "/draw", "scope": args.scope, "scope_name": SCOPES[args.scope][0],
                "areas": list(SCOPES[args.scope][1]), "terms": scope_terms(args.scope),
                "registry": {"api": REGISTRY, "api_version": version.get("apiVersion"),
                             "data_timestamp": version.get("dataTimestamp"), "retrieved": time.strftime("%Y-%m-%d")},
                "conditions": {"advanced": ADVANCED, "overall_status": STATUSES, "scope": scope_expression(args.scope),
                               "names_per_request": NAMES_PER_REQUEST},
                "compounds": matched, "trials": {nct: trials[nct] for nct in sorted(trials)}}
    path = snapshot_path(args.scope)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(snapshot, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    pairs = sum(len(m["trials"]) for m in matched.values())
    print(f"scope {args.scope}: {len(compounds)} compounds, {sum(1 for m in matched.values() if m['trials'])} with a trial; "
          f"{len(trials)} distinct trials, {pairs} trial-compound pairs; registry data of {version.get('dataTimestamp')}")
    print(f"snapshot: {path}")
    return 0


def load_snapshot(scope: int) -> dict:
    return json.loads(snapshot_path(scope).read_text(encoding="utf-8"))


# ── full records and abstracts ───────────────────────────────────────────────────────────────────────────────────

RECORDS_DIR = CACHE / "records"
ABSTRACTS = CACHE / "abstracts.json"


def linked_pmids(study: dict) -> list[dict]:
    """The publications the registry links to a trial as its results: references of type RESULT or DERIVED that carry
    a PMID, each once, RESULT before DERIVED, then by PMID."""
    seen: dict[str, dict] = {}
    for ref in (study.get("protocolSection", {}).get("referencesModule", {}).get("references") or ()):
        if ref.get("type") in LINKED_TYPES and ref.get("pmid"):
            seen.setdefault(str(ref["pmid"]), {"pmid": str(ref["pmid"]), "type": ref["type"]})
    return sorted(seen.values(), key=lambda r: (LINKED_TYPES.index(r["type"]), int(r["pmid"])))


def load_record(nct: str) -> dict:
    return json.loads((RECORDS_DIR / f"{nct}.json").read_text(encoding="utf-8"))


def load_abstracts() -> dict:
    return json.loads(ABSTRACTS.read_text(encoding="utf-8")) if ABSTRACTS.is_file() else {}


def cmd_fetch(args) -> int:
    """The full registry record (with its posted results) of each listed trial, and the PubMed abstract of every
    publication the registry links to it. Requests carry NCT ids and PMIDs and nothing else."""
    from scripts.atlas import study_records as sr
    ncts = sorted(set(json.loads(Path(args.list).read_text(encoding="utf-8"))))
    RECORDS_DIR.mkdir(parents=True, exist_ok=True)
    todo = [n for n in ncts if args.refresh or not (RECORDS_DIR / f"{n}.json").is_file()]
    with _client() as client:
        def one(nct: str) -> str:
            study = _get(client, f"studies/{nct}")
            (RECORDS_DIR / f"{nct}.json").write_text(json.dumps(study, ensure_ascii=False, sort_keys=True) + "\n",
                                                     encoding="utf-8")
            return nct
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            for n, _ in enumerate(pool.map(one, todo), 1):
                if n % 50 == 0 or n == len(todo):
                    print(f"{n} of {len(todo)} records fetched", flush=True)
    pmids = sorted({ref["pmid"] for nct in ncts for ref in linked_pmids(load_record(nct))}, key=int)
    cache = load_abstracts()
    missing = [p for p in pmids if args.refresh or p not in cache]
    if missing:
        fetched = sr.fetch_abstracts(missing)
        today = time.strftime("%Y-%m-%d")
        for pmid, entry in fetched.items():
            entry["retrieved"] = today
            cache[pmid] = entry
        ABSTRACTS.write_text(json.dumps(cache, ensure_ascii=False, sort_keys=True) + "\n", encoding="utf-8")
    absent = [p for p in pmids if p not in cache]
    print(f"{len(ncts)} trials ({len(todo)} fetched now); {len(pmids)} linked PMIDs, {len(missing) - len(absent)} fetched now, "
          f"{len(absent)} not returned by PubMed, {sum(1 for p in pmids if p in cache and not cache[p]['abstract'])} "
          f"without an abstract")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    draw = sub.add_parser("draw", help="the registry search of one scope")
    draw.add_argument("--scope", type=int, choices=sorted(SCOPES), required=True)
    draw.add_argument("--workers", type=int, default=4)
    draw.set_defaults(func=cmd_draw)
    fetch = sub.add_parser("fetch", help="full records and linked abstracts of the listed trials")
    fetch.add_argument("--list", required=True, help="a JSON list of NCT ids")
    fetch.add_argument("--workers", type=int, default=4)
    fetch.add_argument("--refresh", action="store_true")
    fetch.set_defaults(func=cmd_fetch)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
