#!/usr/bin/env python3
"""Trial outcomes drawn from ClinicalTrials.gov by one rule (docs/atlas_pln/eval/TRIAL_OUTCOMES.md, item D1).

The rule is Part 1 of that page and was committed before any trial was screened. This script does the parts of it that
are mechanical. It never decides whether a trial is included and never reads a result: the trials were read by a model
(the standing rule of this repository: free text is read by the model, never by regular expressions).

    draw      the registry search of one scope -> a local snapshot (git-ignored)
    fetch     the full registry record and the linked PubMed abstracts of the trials the first pass kept
    build     data/atlas/trial_outcomes.json from the snapshot, the readers' answer files and the rulings
    check     the file against itself, the knowledge base and (when the local copy is there) the quoted sources
    render    Part 2 of the page, every figure generated from data/atlas/trial_outcomes.json

    python scripts/atlas/trial_outcomes.py draw --scope 1
    python scripts/atlas/trial_outcomes.py fetch --list <kept.json>
    python scripts/atlas/trial_outcomes.py build --reading <folder of the answer files>
    python scripts/atlas/trial_outcomes.py check [--offline]
    python scripts/atlas/trial_outcomes.py render [--check]

The readers' guides and the kits that printed the records for them are in scripts/atlas/trial_reading/.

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


# ── the set: the screening, the two readings, the rulings ────────────────────────────────────────────────────────

REASONS = ("no_compound_test", "not_clinical", "no_atlas_area", "other_scope", "no_result_readable")
LABELS = ("benefit", "null", "harm")
READERS = ("a", "b")
#: the folder the readers' guides and kits are kept in, as the readers were given them
READING = ROOT / "scripts" / "atlas" / "trial_reading"
BEGIN, END = "<!-- BEGIN GENERATED: the draw and the set -->", "<!-- END GENERATED -->"


def _answers(folder: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for path in sorted(Path(folder).glob("answers_*.jsonl")):
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                out[row["nct"]] = row
    return out


def _shape(records: Sequence[dict], compound: str) -> dict:
    """One reader's answer for one compound of a trial: {area: label} of what it included, and its exclusion reason."""
    mine = [r for r in records if r["compound"] == compound]
    return {"areas": {r["area"]: r["label"] for r in mine if r.get("include")},
            "reason": next((r.get("reason") for r in mine if not r.get("include")), None)}


def compare(reading: dict, compound: str) -> str:
    """How the two readings of one trial stand for one compound: `both exclude`, `both include` (the same areas and
    the same label in each), or what they differ in: `inclusion`, `area` or `label`."""
    a, b = (_shape(reading[who], compound) for who in READERS)
    if bool(a["areas"]) != bool(b["areas"]):
        return "inclusion"
    if not a["areas"]:
        return "both exclude"
    if set(a["areas"]) != set(b["areas"]):
        return "area"
    return "both include" if a["areas"] == b["areas"] else "label"


def settle(data: dict) -> tuple[list[dict], list[dict]]:
    """(records, excluded) of the fully read trials, from the two readings and the rulings alone: what both readers
    agree on stands unless a ruling overrules it, and where they differ a ruling must exist. A record is a trial, a
    compound, an area and a label, with the sentence the label rests on; `pmids` are the publications the registry
    links to the trial plus the one read, which the backtest hides with the trial."""
    rulings = {(r["nct"], r["compound"]): r for r in data["rulings"]}
    records: list[dict] = []
    excluded: list[dict] = []
    for nct in sorted(data["trials"]):
        trial = data["trials"][nct]
        reading = trial.get("reading")
        if not reading:
            continue
        for compound in trial["compounds"]:
            state = compare(reading, compound)
            ruling = rulings.get((nct, compound))
            decision = ruling["decision"] if ruling else {}
            if ruling is None and state not in ("both include", "both exclude"):
                raise SystemExit(f"{nct} / {compound}: the readers differ ({state}) and no ruling is recorded")
            entry = {"nct": nct, "compound": compound, "readers": state}
            if ruling:
                entry["ruling"] = ruling["kind"]
            if "same_trial_as" in decision:
                excluded.append({**entry, "reason": "same_trial", "same_trial_as": decision["same_trial_as"]})
                continue
            if not decision.get("include", state == "both include"):
                reasons = {who: _shape(reading[who], compound)["reason"] for who in READERS}
                excluded.append({**entry, "reason": decision.get("reason") or reasons["a"] or reasons["b"],
                                 "reasons": reasons})
                continue
            for r in reading[decision.get("take", "a")]:
                if r["compound"] != compound or not r.get("include"):
                    continue
                source = decision.get("source", r["source"])
                pmids = set(trial["linked_pmids"]) | ({source[5:]} if source.startswith("pmid:") else set())
                records.append({**entry, "disease": r["area"], "label": decision.get("label", r["label"]),
                                "source": source, "quote": decision.get("quote", r["quote"]),
                                "primary_outcome": r["primary_outcome"], "comparison": r["comparison"],
                                "pmids": sorted(pmids, key=int)})
    for gone in excluded:
        if gone["reason"] != "same_trial":
            continue
        kept = [r for r in records if r["nct"] == gone["same_trial_as"] and r["compound"] == gone["compound"]]
        if not kept:
            raise SystemExit(f"{gone['nct']} / {gone['compound']}: no record of {gone['same_trial_as']} to join")
        for r in kept:
            r["other_nct"] = sorted(set(r.get("other_nct", [])) | {gone["nct"]})
            r["pmids"] = sorted(set(r["pmids"]) | set(data["trials"][gone["nct"]]["linked_pmids"]), key=int)
    order = ("nct", "compound", "disease", "label", "source", "quote", "primary_outcome", "comparison", "readers",
             "ruling", "other_nct", "pmids")
    records = [{key: r[key] for key in order if key in r} for r in records]
    return records, excluded


def _count(values: Iterable[Any]) -> dict:
    out: dict = {}
    for v in values:
        out[str(v)] = out.get(str(v), 0) + 1
    return dict(sorted(out.items(), key=lambda kv: (-kv[1], kv[0])))


def summary(data: dict) -> dict:
    """Every count the page states, from the file alone."""
    trials = data["trials"]
    first = [t["first_pass"] for t in trials.values()]
    dropped = [t for t in trials.values() if t["first_pass"]["decision"] == "drop"]
    checked = [t for t in trials.values() if t.get("check")]
    again = [t for t in checked if t["check"]["decision"] == "drop"]
    read = {nct: t for nct, t in trials.items() if t.get("reading")}
    records, excluded = data["records"], data["excluded"]
    in_set = {r["nct"] for r in records} | {n for r in records for n in r.get("other_nct", ())}
    states = [compare(t["reading"], c) for t in read.values() for c in t["compounds"]]
    both = [(nct, c) for nct, t in read.items() for c in t["compounds"] if compare(t["reading"], c) == "both include"]
    agreed_records = sum(len(_shape(read[nct]["reading"]["a"], c)["areas"]) for nct, c in both)
    same_reason = sum(1 for t in read.values() for c in t["compounds"] if compare(t["reading"], c) == "both exclude"
                      and _shape(t["reading"]["a"], c)["reason"] == _shape(t["reading"]["b"], c)["reason"])
    pairs = len(states)
    differ = sum(1 for s in states if s not in ("both include", "both exclude"))
    return {
        "drawn": {"trials": len(trials), "trial_compound_pairs": sum(len(t["compounds"]) for t in trials.values())},
        "first_pass": {"kept": sum(1 for f in first if f["decision"] == "keep"),
                       "kept_with_a_doubt": sum(1 for f in first if f["decision"] == "keep" and f.get("doubt")),
                       "dropped": len(dropped), "dropped_by_reason": _count(t["first_pass"]["reason"] for t in dropped)},
        "check_of_drops": {"sampled": len(checked), "dropped_again": len(again),
                           "same_reason": sum(1 for t in again if t["check"]["reason"] == t["first_pass"]["reason"]),
                           "kept": sorted(nct for nct, t in trials.items() if t.get("check") and t["check"]["decision"] == "keep"),
                           "of_them_in_the_set": sorted(nct for nct, t in trials.items() if t.get("check")
                                                        and t["check"]["decision"] == "keep" and nct in in_set)},
        "full_reading": {"trials": len(read), "trial_compound_pairs": pairs,
                         "both_exclude": states.count("both exclude"), "both_exclude_same_reason": same_reason,
                         "both_include_same_areas_and_labels": states.count("both include"),
                         "differ": _count(s for s in states if s not in ("both include", "both exclude")),
                         "agreement_on_inclusion": (pairs - states.count("inclusion")) / pairs if pairs else None,
                         "agreement_overall": (pairs - differ) / pairs if pairs else None,
                         "records_both_readers_gave": agreed_records},
        "rulings": _count(r["kind"] for r in data["rulings"]),
        "set": {"records": len(records), "trials": len({r["nct"] for r in records}),
                "compounds": len({r["compound"] for r in records}),
                "pairs": len({(r["compound"], r["disease"]) for r in records}),
                "by_label": {label: sum(1 for r in records if r["label"] == label) for label in LABELS},
                "by_disease": _count(r["disease"] for r in records),
                "by_source": _count("posted results" if r["source"] == "posted" else "linked abstract" for r in records),
                "decided_by_a_ruling": sum(1 for r in records if r.get("ruling"))},
        "excluded": {"trial_compound_pairs": len(excluded), "by_reason": _count(e["reason"] for e in excluded),
                     "trials_with_no_record": len(read) - len({r["nct"] for r in records})},
    }


def cmd_build(args) -> int:
    """Assemble data/atlas/trial_outcomes.json from the snapshot, the screening and reading files of the given folder,
    and the rulings. Decides nothing: every decision in the file is a reader's or a ruling's."""
    folder = Path(args.reading)
    snap = load_snapshot(args.scope)
    drawn: dict[str, list[str]] = {}
    for symbol, entry in snap["compounds"].items():
        for nct in entry["trials"]:
            drawn.setdefault(nct, []).append(symbol)
    first = json.loads((folder / "first_pass.json").read_text(encoding="utf-8"))
    sample = json.loads((folder / "check" / "sample.json").read_text(encoding="utf-8"))
    second = _answers(folder / "check")
    readings = {who: _answers(folder / f"reader_{who}") for who in READERS}
    if set(first) != set(drawn) or set(sample["sample"]) != set(second) or set(readings["a"]) != set(readings["b"]):
        raise SystemExit("the screening and reading files do not cover the same trials as the snapshot")
    trials: dict[str, dict] = {}
    for nct in sorted(drawn):
        f = first[nct]
        entry: dict = {"scope": args.scope, "compounds": sorted(drawn[nct]),
                       "first_pass": {k: f[k] for k in ("decision", "reason", "area", "doubt") if f.get(k)}}
        if nct in second:
            entry["check"] = {k: second[nct][k] for k in ("decision", "reason", "area", "doubt") if second[nct].get(k)}
        if nct in readings["a"]:
            entry["linked_pmids"] = [ref["pmid"] for ref in linked_pmids(load_record(nct))]
            entry["reading"] = {who: readings[who][nct]["records"] for who in READERS}
        trials[nct] = entry
    studies = snap["trials"].values()
    data: dict = {
        "schema": SCHEMA, "generated_by": "scripts/atlas/trial_outcomes.py build",
        "rule": "docs/atlas_pln/eval/TRIAL_OUTCOMES.md",
        "scopes": [{"scope": args.scope, "name": snap["scope_name"], "areas": snap["areas"], "registry": snap["registry"],
                    "conditions": snap["conditions"], "compounds_searched": len(snap["compounds"]),
                    "compounds_with_a_trial": sum(1 for e in snap["compounds"].values() if e["trials"]),
                    "by_status": _count(s["protocolSection"]["statusModule"].get("overallStatus") for s in studies),
                    "with_posted_results": sum(1 for s in studies if s.get("hasResults")),
                    "check_sample_seed": sample["seed"]}],
        "rulings": json.loads((folder / "adjudication.json").read_text(encoding="utf-8")),
        "trials": trials,
    }
    data["records"], data["excluded"] = settle(data)
    data["summary"] = summary(data)
    out = {key: data[key] for key in ("schema", "generated_by", "rule", "scopes", "summary", "rulings", "records",
                                      "excluded", "trials")}
    DATA.write_text(json.dumps(out, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    s = data["summary"]["set"]
    print(f"wrote {DATA.relative_to(ROOT)}: {s['records']} records of {s['trials']} trials, {s['by_label']}")
    return 0


def load_data() -> dict:
    return json.loads(DATA.read_text(encoding="utf-8"))


def _kit():
    import importlib.util
    spec = importlib.util.spec_from_file_location("trial_reading_kit_full", READING / "kit_full.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def problems(data: dict, offline: bool = False) -> tuple[list[str], dict]:
    """What is wrong with the file, and what was checked. The records must follow from the readings and the rulings;
    every compound must be a pool compound and every disease an area of a drawn scope; and, when the local copy of the
    sources is there, every quote must be in the source it names (the registry record as the reader saw it, or the
    abstract of a publication the registry links to the trial)."""
    out: list[str] = []
    compounds, pools = universe()
    areas = {a for scope in data["scopes"] for a in scope["areas"]}
    records, excluded = settle(data)
    if records != data["records"] or excluded != data["excluded"]:
        out.append("`records` and `excluded` do not follow from the readings and the rulings (run `build`)")
    if summary(data) != data["summary"]:
        out.append("`summary` does not follow from the file (run `build`)")
    seen = set()
    for r in data["records"]:
        key = (r["nct"], r["compound"], r["disease"])
        where = " / ".join(key)
        if key in seen:
            out.append(f"{where}: recorded twice")
        seen.add(key)
        if r["compound"] not in compounds:
            out.append(f"{where}: not a pool compound of the knowledge base")
        if r["disease"] not in areas or r["disease"] not in pools:
            out.append(f"{where}: not an area of a drawn scope with a candidate pool")
        if r["label"] not in LABELS:
            out.append(f"{where}: label {r['label']!r}")
        if not str(r["quote"]).strip():
            out.append(f"{where}: no quote")
    for nct, trial in data["trials"].items():
        kept = trial["first_pass"]["decision"] == "keep" or (trial.get("check") or {}).get("decision") == "keep"
        if kept != bool(trial.get("reading")):
            out.append(f"{nct}: kept by the screening and not read in full, or read without being kept")
        for who in READERS:
            for r in (trial.get("reading") or {}).get(who, ()):
                if r["compound"] not in trial["compounds"]:
                    out.append(f"{nct}: reader {who} answered for {r['compound']}, which was not drawn")
    for r in data["rulings"]:
        if r["nct"] not in data["trials"] or r["compound"] not in data["trials"][r["nct"]]["compounds"]:
            out.append(f"a ruling names {r['nct']} / {r['compound']}, which was not drawn")
    checked = {"quotes": 0, "quotes_not_checked": 0}
    have = RECORDS_DIR.is_dir() and ABSTRACTS.is_file()
    if not have and not offline:
        out.append("the local copy of the sources is missing (run `fetch`, or pass --offline to skip the quotes)")
    if have:
        kit = _kit()
        table = load_abstracts()
        blocks: dict[str, str] = {}

        def source_text(nct: str, source: str) -> Optional[str]:
            if source == "posted":
                if nct not in blocks:
                    path = RECORDS_DIR / f"{nct}.json"
                    blocks[nct] = (kit.norm(kit.render(nct, json.loads(path.read_text(encoding="utf-8")),
                                                       data["trials"][nct]["compounds"], table)) if path.is_file() else None)
                return blocks[nct]
            entry = table.get(source[5:])
            return kit.norm(kit.abstract_text(entry)) if entry else None

        quoted = [(r["nct"], r["compound"], r["source"], r["quote"], "the set") for r in data["records"]]
        quoted += [(nct, r["compound"], r["source"], r["quote"], f"reader {who}") for nct, t in data["trials"].items()
                   for who in READERS for r in (t.get("reading") or {}).get(who, ()) if r.get("include")]
        for nct, compound, source, quote, whose in quoted:
            if source != "posted" and source[5:] not in data["trials"][nct]["linked_pmids"]:
                out.append(f"{nct} / {compound} ({whose}): {source} is not a publication the registry links to the trial")
                continue
            text = source_text(nct, source)
            if text is None:
                checked["quotes_not_checked"] += 1
            elif kit.norm(quote) not in text:
                out.append(f"{nct} / {compound} ({whose}): the quote is not in {source}")
            else:
                checked["quotes"] += 1
    return out, checked


def cmd_check(args) -> int:
    data = load_data()
    found, checked = problems(data, offline=args.offline)
    s = data["summary"]["set"]
    print(f"{s['records']} records of {s['trials']} trials; {checked['quotes']} quotes found in their sources, "
          f"{checked['quotes_not_checked']} not checked (source not in the local copy); {len(found)} problems")
    for line in found[:40]:
        print("  " + line)
    return 1 if found else 0


# ── Part 2 of the page ───────────────────────────────────────────────────────────────────────────────────────────

BACKTEST_RESULTS = ROOT / "docs" / "atlas_pln" / "eval" / "backtest_report.json"


def _share(k: int, n: int) -> str:
    return f"{k:,} of {n:,}" + (f" ({100 * k / n:.1f}%)" if n else "")


def _decision(ruling: dict) -> str:
    d = ruling["decision"]
    if "same_trial_as" in d:
        return f"one record, kept under {d['same_trial_as']}"
    if not d["include"]:
        return f"excluded (`{d['reason']}`)"
    return "included" + (f", label {d['label']}" if d.get("label") else f", as reader {d['take'].upper()} read it"
                         if d.get("take") else "")


def render_page(data: dict, backtest: Optional[dict] = None) -> str:
    """Part 2 of the page: every figure from the data file, and the backtest's headline figures when the given backtest
    results were made from this very file."""
    s, scopes = data["summary"], data["scopes"]
    first, check, full, the_set = s["first_pass"], s["check_of_drops"], s["full_reading"], s["set"]
    lines: list[str] = []
    add = lines.append
    add(BEGIN)
    add("# Part 2. The draw and the set")
    add("")
    add("Generated by `scripts/atlas/trial_outcomes.py render` from `data/atlas/trial_outcomes.json`. Do not edit between "
        "the markers by hand.")
    add("")
    add("## What was drawn")
    add("")
    drawn_scopes = {scope["scope"] for scope in scopes}
    for scope in scopes:
        reg = scope["registry"]
        add(f"- **Scope {scope['scope']}, {scope['name']}**: " + ", ".join(scope["areas"]) + ".")
        add(f"- Registry: ClinicalTrials.gov, API version {reg['api_version']}, data of {reg['data_timestamp'][:10]}, "
            f"retrieved {reg['retrieved']}.")
        add(f"- {scope['compounds_searched']} pool compounds were searched by their names; "
            f"{scope['compounds_with_a_trial']} have at least one trial that meets the draw's conditions.")
        add(f"- {s['drawn']['trials']:,} trials were drawn ("
            + ", ".join(f"{n:,} {status.lower()}" for status, n in scope["by_status"].items())
            + f"; {scope['with_posted_results']:,} with posted results), which is {s['drawn']['trial_compound_pairs']:,} "
              f"(trial, compound) pairs.")
    rest = [f"{number} ({name})" for number, (name, _) in SCOPES.items() if number not in drawn_scopes]
    if rest:
        add(f"- Not drawn: " + ", ".join(f"scope {text}" for text in rest) + ".")
    add("")
    add("## Screening")
    add("")
    add("| stage | trials |")
    add("|---|---:|")
    add(f"| drawn | {s['drawn']['trials']:,} |")
    add(f"| dropped at the first pass | {first['dropped']:,} |")
    for reason, n in first["dropped_by_reason"].items():
        add(f"| · `{reason}` | {n:,} |")
    add(f"| kept at the first pass | {first['kept']:,} |")
    add(f"| kept by the check of the drops | {len(check['kept'])} |")
    add(f"| read in full by two readers | {full['trials']:,} |")
    add(f"| with at least one record in the set | {the_set['trials']:,} |")
    add("")
    add(f"- The first pass kept a trial whenever it was in doubt: {first['kept_with_a_doubt']} of the {first['kept']} "
        f"kept trials carry a stated doubt.")
    seed = ", ".join(str(scope["check_sample_seed"]) for scope in scopes)
    rate = len(check["of_them_in_the_set"]) / check["sampled"] if check["sampled"] else 0.0
    add(f"- **Check of the drops.** A seeded sample of {_share(check['sampled'], first['dropped'])} dropped trials (seed "
        f"{seed}) was screened again by a reader who saw neither the first decision nor its reason: "
        f"{check['dropped_again']} were dropped again ({check['same_reason']} for the same reason) and "
        f"{len(check['kept'])} kept and read in full ({', '.join(check['kept']) or 'none'}). "
        f"{len(check['of_them_in_the_set'])} of the sampled drops ended in the set ({100 * rate:.1f}%). The rule reads "
        f"every dropped trial a second time when that share is above 5%; "
        + ("it is, so they were." if rate > 0.05 else "it is not, so they were not."))
    add("")
    add("What the full reading excluded, by (trial, compound) pair:")
    add("")
    add("| reason | pairs |")
    add("|---|---:|")
    for reason, n in s["excluded"]["by_reason"].items():
        add(f"| `{reason}`" + (" (a second registration of a trial already in the set)" if reason == "same_trial" else "")
            + f" | {n} |")
    add(f"| all | {s['excluded']['trial_compound_pairs']} |")
    add("")
    unread = [e for e in data["excluded"] if e["reason"] == "no_result_readable"]
    add(f"**Unread.** For {len(unread)} pairs the trial tests the compound on a clinical outcome of the scope, and "
        f"neither the posted results nor a linked abstract gives a result for it that can be read. They are in no "
        f"figure: " + ", ".join(f"{e['nct']} ({e['compound']})" for e in unread) + ".")
    add("")
    add("## Two readers")
    add("")
    pairs = full["trial_compound_pairs"]
    agree = pairs - full["differ"].get("inclusion", 0)
    add(f"- {full['trials']} trials, {pairs} (trial, compound) pairs, each read by two readers who did not see each "
        f"other's answers.")
    add(f"- **Inclusion: the readers agree on {_share(agree, pairs)} pairs.** Both exclude {full['both_exclude']} (for "
        f"the same reason in {full['both_exclude_same_reason']}) and both include "
        f"{pairs - full['both_exclude'] - sum(full['differ'].values())}.")
    both = pairs - full["both_exclude"] - full["differ"].get("inclusion", 0)
    add(f"- **Area and label: among the {both} pairs both include, the areas are the same in "
        f"{both - full['differ'].get('area', 0)} and the label is the same in "
        f"{both - full['differ'].get('area', 0) - full['differ'].get('label', 0)}** "
        f"({full['records_both_readers_gave']} records, a pair with outcomes in two areas giving two).")
    kinds = s["rulings"]
    said = {"readers differ": "where the readers differ", "both readers overruled": "where both readers were overruled",
            "one trial, two registry records": "for a trial registered twice"}
    add(f"- Rulings by the main session, each from the quoted source text: "
        + ", ".join(f"{n} {said.get(kind, kind)}" for kind, n in kinds.items()) + ". After them the set is "
        f"{the_set['records']} records, {the_set['records'] - the_set['decided_by_a_ruling']} exactly as both readers "
        f"gave them and {the_set['decided_by_a_ruling']} as a ruling set them.")
    add("- The two readers are two runs of the same model on the same guide. They are blind to each other, not "
        "independent in the way two people are: the agreement measures how repeatable the reading is, and a mistake "
        "the guide invites would be made twice.")
    add("")
    add("| trial | compound | kind | ruling | why |")
    add("|---|---|---|---|---|")
    for r in data["rulings"]:
        add(f"| {r['nct']} | {r['compound']} | {r['kind']} | {_decision(r)} | {' '.join(r['why'].split()).replace('|', '/')} |")
    add("")
    add("## The set")
    add("")
    add(f"{the_set['records']} records from {the_set['trials']} trials: {the_set['compounds']} compounds, "
        f"{the_set['pairs']} (compound, disease) pairs. "
        + "The label was read from " + " and from ".join(
            f"{'a ' if source == 'linked abstract' else ''}{source} in {n}" for source, n in the_set["by_source"].items())
        + ".")
    add("")
    add("| disease area | records | benefit | null | harm |")
    add("|---|---:|---:|---:|---:|")
    for disease, n in the_set["by_disease"].items():
        counts = {label: sum(1 for r in data["records"] if r["disease"] == disease and r["label"] == label)
                  for label in LABELS}
        add(f"| {disease} | {n} | {counts['benefit']} | {counts['null']} | {counts['harm']} |")
    add(f"| all | {the_set['records']} | " + " | ".join(str(the_set["by_label"][label]) for label in LABELS) + " |")
    add("")
    per_compound = _count(r["compound"] for r in data["records"])
    top = list(per_compound.items())[:8]
    add(f"- The records are spread unevenly over compounds: " + ", ".join(f"{c} {n}" for c, n in top)
        + f"; {sum(1 for n in per_compound.values() if n == 1)} compounds have one record.")
    several = _count(r["nct"] for r in data["records"])
    add(f"- {sum(1 for n in several.values() if n > 1)} trials give more than one record (two compounds of the pool in "
        f"separate arms, or one drug under two names of the knowledge base).")
    add("")
    add("## What the backtest found")
    add("")
    sha = hashlib.sha256(DATA.read_bytes()).hexdigest() if DATA.is_file() else None
    drawn = (backtest or {}).get("trial_outcomes")
    if not drawn or drawn.get("sha256") != sha:
        add("The backtest report beside this page was not made from this file. Run "
            "`python -m scripts.atlas.eval.backtest --trial-outcomes`, then `render` again.")
    else:
        from scripts.atlas.eval import backtest as bt
        ids = [p["id"] for p in backtest["policies"]]
        alone, both_sets = drawn["sets"]["registry"], drawn["sets"]["both"]
        left = alone["coverage"]["route_left"]
        named = (("the knowledge base's own units", backtest["by_policy"], drawn["knowledge_base_differences"]),
                 ("the registry-drawn units alone", alone["by_policy"], alone["differences"]),
                 ("both together", both_sets["by_policy"], both_sets["differences"]))
        add(f"From `backtest_report.json` (made from this file, sha256 `{sha[:12]}`); the full tables are in "
            f"`BACKTEST_REPORT.md` under \"With the trial outcomes drawn from the registry\".")
        add("")
        add(f"- **Target and reached.** The target was {drawn['target_null_or_harm_with_a_route']} null or harm results "
            f"that keep a route after the hold-out. Reached: **{drawn['null_or_harm_with_a_route']}** ({left['null']} "
            f"null, {left['harm']} harm) from {left['other_compounds']} compounds, beside {left['benefit']} benefit "
            f"results with a route left. {alone['coverage']['no_route_left']['units']} of the "
            f"{alone['coverage']['ranked']['units']} units have no route left.")
        held = drawn["already_in_the_knowledge_base"]
        agree = sum(1 for h in held if h["agree"])
        add(f"- **Already in the knowledge base.** {len(held)} records are trials the knowledge base already holds for "
            f"the same compound and disease; the label read here and the knowledge base's own label agree in "
            f"{bt._of(agree, len(held)) if held else 'none (there are none)'}"
            + ("" if agree == len(held) else ": " + "; ".join(
                f"{h['unit'].replace('|', ' / ')} (read {h['label']}, knowledge base {h['knowledge_base_label']})"
                for h in held if not h["agree"]))
            + f". {len(drawn['same_trial_under_another_disease'])} times the knowledge base holds the trial under "
              f"another disease of the compound.")
        add(f"- **Outside the pool.** {drawn['audit_units']} of the {drawn['records']} records are of a compound outside "
            f"the candidate pool of the trial's disease and are ranked by an audit request.")
        add("")
        add("AUC of the route-only score, benefit against null and harm, units with a route left (95% interval; "
            "benefit / null or harm units):")
        add("")
        add("| rule set | " + " | ".join(name for name, _, _ in named) + " |")
        add("|---|---|---|---|")
        for pid in ids:
            cells = []
            for _, by, _ in named:
                c = by[pid]["comparisons"]["route_left"]
                cells.append(f"{bt._f(c['auc'], 2)} ({bt._iv(c['interval'])}; {c['benefit']} / {c['other']})")
            add(f"| `{pid}` | " + " | ".join(cells) + " |")
        add("")
        for name, by, differences in named:
            add(f"- On {name}: {bt._verdict(by, ids)}; {bt._apart(differences)}.")
        repeated = bt._not_repeated(drawn["knowledge_base_differences"], alone["differences"])
        if repeated:
            add(f"- {repeated[0].upper()}{repeated[1:]}: those differences rest on the knowledge base's own few null or "
                f"harm units and are not a ranking of the rule sets.")
    add("")
    add(END)
    return "\n".join(lines)


def cmd_render(args) -> int:
    """Write Part 2 between its markers in the page (appended on the first run). Everything outside the markers is
    left as it is."""
    data = load_data()
    backtest = json.loads(BACKTEST_RESULTS.read_text(encoding="utf-8")) if BACKTEST_RESULTS.is_file() else None
    part = render_page(data, backtest)
    text = DOC.read_text(encoding="utf-8")
    if BEGIN in text and END in text:
        head, rest = text.split(BEGIN, 1)
        new = head + part + rest.split(END, 1)[1]
    else:
        new = text.rstrip("\n") + "\n\n" + part + "\n"
    if args.check:
        if new != text:
            print(f"{DOC.relative_to(ROOT)} is not what `render` would write")
            return 1
        print(f"{DOC.relative_to(ROOT)}: Part 2 is what `render` writes")
        return 0
    DOC.write_text(new, encoding="utf-8")
    print(f"wrote Part 2 of {DOC.relative_to(ROOT)}")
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
    build = sub.add_parser("build", help="assemble the data file from the screening and reading files and the rulings")
    build.add_argument("--scope", type=int, choices=sorted(SCOPES), default=1)
    build.add_argument("--reading", required=True, help="the folder with first_pass.json, check/, reader_a/, reader_b/ "
                                                        "and adjudication.json")
    build.set_defaults(func=cmd_build)
    check = sub.add_parser("check", help="check the data file against itself, the knowledge base and the sources")
    check.add_argument("--offline", action="store_true", help="skip the quotes when the local copy of the sources is missing")
    check.set_defaults(func=cmd_check)
    render = sub.add_parser("render", help="write Part 2 of the page from the data file")
    render.add_argument("--check", action="store_true", help="fail if the page is not what would be written")
    render.set_defaults(func=cmd_render)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
