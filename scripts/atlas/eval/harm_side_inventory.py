"""What evidence could count against a compound in the Atlas ranking: the inventory of item D5 (docs/atlas_pln/ACTION_POINTS.md).

    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.harm_side_inventory           # write the page
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.harm_side_inventory --check   # write nothing; exit 1 if the page differs

The question
------------
The backtest (docs/atlas_pln/eval/BACKTEST_REPORT.md) could not tell the truth-value rule sets apart, because the
knowledge base stores almost only protective links: of the 217 registry-drawn cardiovascular trial results, 129 are null
and 2 are harm, and 68 of those 131 belong to a compound-outcome pair that still keeps a protective route after the
hold-out. Nothing stored points the other way. This page lists, for each of the 68, one kind of evidence that, had it been
stored, would have pointed against the protective route, and counts them.

What is read and what is judged
-------------------------------
* The 68 are not chosen here. They are the units of docs/atlas_pln/eval/backtest_report.json (`trial_outcomes.unit_rows`)
  with status `route` and a label other than `benefit`. The page states that the report was made from the same
  data/atlas/trial_outcomes.json (its sha256 is compared) and fails if it was not.
* The kind of each of the 68 is a judgement of a reader who read the record, stored as data in
  data/atlas/harm_side_decisions.json with a one-sentence reason. No word list, no pattern and no score decides any of
  them; this script only checks them (the same 68 units, a valid kind, the harm label of a harm trial, and that every
  safety finding quoted there is a relation of the compound in data/atlas/safety.json) and counts them.
* Everything else on the page (the route each unit keeps, the source of each result, the compounds, the numbers of the
  proposal) is computed from data/atlas/trial_outcomes.json, docs/atlas_pln/eval/backtest_report.json,
  data/atlas/safety.json and data/atlas/study_records.json.

The proposal at the end of the page is the author's, marked as such, and decides nothing. No scoring changes; no engine runs.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Optional

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "scripts.atlas.eval"

from .common import EVAL_DOCS, REPO  # noqa: E402

DATA = REPO / "data" / "atlas"
DECISIONS = DATA / "harm_side_decisions.json"
TRIAL_OUTCOMES = DATA / "trial_outcomes.json"
SAFETY = DATA / "safety.json"
STUDY_RECORDS = DATA / "study_records.json"
BACKTEST_JSON = EVAL_DOCS / "backtest_report.json"
REPORT = EVAL_DOCS / "HARM_SIDE_INVENTORY.md"

KINDS = ("null_trial", "harm_trial", "safety_finding", "population_mismatch", "dose_formulation_mismatch",
         "endpoint_mismatch")
KIND_TEXT = {
    "null_trial": "the null trial itself, stored as evidence against the route",
    "harm_trial": "a trial that found harm, stored on the harmful side",
    "safety_finding": "a finding already in `safety.json` that matches what the record shows",
    "population_mismatch": "the route's support is from a different population than the trial's",
    "dose_formulation_mismatch": "the route's support is from a different dose, schedule or formulation",
    "endpoint_mismatch": "the route is about a different outcome than the trial measured",
}
ROUTE_KINDS = ("animal_lifespan", "biomarker", "mechanism")
ROUTE_TEXT = {"animal_lifespan": "animal lifespan", "biomarker": "biomarker", "mechanism": "gene, pathway, mechanism"}


class InventoryError(RuntimeError):
    pass


# ── reading the data ─────────────────────────────────────────────────────────────

def _json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def route_kind(path: str) -> str:
    """The kind of a route from the node types of its path (`compound → biomarker → disease`): a path structure, not text."""
    nodes = [n.strip() for n in path.split("→")]
    if "animal lifespan" in nodes:
        return "animal_lifespan"
    if "biomarker" in nodes:
        return "biomarker"
    return "mechanism"


def load(decisions_path: Path = DECISIONS) -> dict:
    """Everything the page is made of, with the checks that make it trustworthy."""
    backtest = _json(BACKTEST_JSON)["trial_outcomes"]
    sha = hashlib.sha256(Path(TRIAL_OUTCOMES).read_bytes()).hexdigest()
    if sha != backtest["sha256"]:
        raise InventoryError(f"backtest_report.json was made from trial_outcomes.json {backtest['sha256'][:12]}, "
                             f"which is not the file on disk ({sha[:12]})")
    outcomes = _json(TRIAL_OUTCOMES)
    records = {f"{r['compound']}|{r['disease']}|{r['nct']}": r for r in outcomes["records"]}
    rows = {r["unit"]: r for r in backtest["unit_rows"]}
    if set(rows) != set(records):
        raise InventoryError("the units of the backtest report are not the records of trial_outcomes.json")
    units = [u for u in rows if rows[u]["status"] == "route" and rows[u]["label"] != "benefit"]
    if len(units) != backtest["null_or_harm_with_a_route"]:
        raise InventoryError(f"{len(units)} units keep a route; the report says {backtest['null_or_harm_with_a_route']}")
    safety = {e["symbol"]: e for e in _json(SAFETY)["compounds"]}
    decisions = _json(decisions_path)
    by_unit: dict[str, dict] = {}
    for d in decisions["decisions"]:
        if d["unit"] in by_unit:
            raise InventoryError(f"two decisions for {d['unit']}")
        by_unit[d["unit"]] = d
    if set(by_unit) != set(units):
        missing, extra = sorted(set(units) - set(by_unit)), sorted(set(by_unit) - set(units))
        raise InventoryError(f"decisions and units differ: missing {missing}, not a unit {extra}")
    for unit, d in by_unit.items():
        label = rows[unit]["label"]
        compound = unit.split("|")[0]
        if d["kind"] not in KINDS:
            raise InventoryError(f"{unit}: unknown kind {d['kind']}")
        if any(k not in KINDS or k == d["kind"] for k in d.get("also", [])):
            raise InventoryError(f"{unit}: bad also {d.get('also')}")
        if (label == "harm") != (d["kind"] == "harm_trial"):
            raise InventoryError(f"{unit}: label {label} and kind {d['kind']} do not go together")
        if not d.get("reason", "").strip().endswith("."):
            raise InventoryError(f"{unit}: the reason is not a sentence")
        if d["basis"] not in decisions["basis_values"]:
            raise InventoryError(f"{unit}: unknown basis {d['basis']}")
        needs_safety = "safety_finding" in [d["kind"], *d.get("also", [])]
        if needs_safety != bool(d.get("safety")):
            raise InventoryError(f"{unit}: a safety finding is quoted if and only if the kind or also says safety_finding")
        held = {(r["class_name"], r["rela"]) for r in safety.get(compound, {}).get("relations", [])}
        for finding in d.get("safety", []):
            if (finding["class_name"], finding["rela"]) not in held:
                raise InventoryError(f"{unit}: {finding} is not a relation of {compound} in safety.json")
    studies = {r["pmid"] for r in _json(STUDY_RECORDS)["records"]}
    return {"outcomes": outcomes, "records": records, "rows": rows, "units": units, "safety": safety,
            "decisions": decisions, "by_unit": by_unit, "studies": studies, "sha": sha}


# ── counting ─────────────────────────────────────────────────────────────────────

def _routes(row: dict) -> list[str]:
    kinds = sorted({route_kind(p) for p in row["patterns"]}, key=ROUTE_KINDS.index)
    return kinds


def _pmid(record: dict) -> Optional[str]:
    return record["source"].split(":", 1)[1] if record["source"].startswith("pmid:") else None


def summarise(data: dict) -> dict:
    units, by_unit, rows, records = data["units"], data["by_unit"], data["rows"], data["records"]
    kinds_of = {u: [by_unit[u]["kind"], *by_unit[u].get("also", [])] for u in units}
    primary = Counter(by_unit[u]["kind"] for u in units)
    reached = Counter(k for u in units for k in kinds_of[u])
    label = Counter(rows[u]["label"] for u in units)
    compounds = Counter(u.split("|")[0] for u in units)
    per_compound = {c: Counter(by_unit[u]["kind"] for u in units if u.split("|")[0] == c) for c in compounds}
    route = Counter(" + ".join(ROUTE_TEXT[k] for k in _routes(rows[u])) for u in units)
    source = Counter("posted results" if records[u]["source"] == "posted" else "linked abstract" for u in units)
    out = {
        "units": len(units), "label": dict(label), "compounds": len(compounds),
        "trials": len({u.split("|")[2] for u in units}), "pairs": len({u.rsplit("|", 1)[0] for u in units}),
        "all_protective": all(set(rows[u]["patterns"].values()) == {"protective"} for u in units),
        "primary": dict(primary), "reached": dict(reached),
        "basis": dict(Counter(by_unit[u]["basis"] for u in units)),
        "route": dict(route), "source": dict(source),
        "compound_counts": dict(compounds),
        "per_compound": {c: dict(v) for c, v in per_compound.items()},
        "with_a_safety_relation": sum(1 for c in compounds if data["safety"].get(c, {}).get("relations")),
        "paper_in_study_records": sum(1 for u in units if _pmid(records[u]) in data["studies"]),
        "papers": sum(1 for u in units if _pmid(records[u])),
    }
    out["harm_outcomes"] = [harm_outcome(data, c) for c in data["decisions"]["harm_outcome_candidates"]]
    out["context"] = context_comparison(data)
    return out


def harm_outcome(data: dict, cand: dict) -> dict:
    """The records of the 68 whose compound has a safety.json relation of this candidate harm outcome."""
    classes = set(cand["safety_classes"])
    hit = [u for u in data["units"]
           if classes & {r["class_name"] for r in data["safety"].get(u.split("|")[0], {}).get("relations", [])}]
    shown = [u for u in hit
             if classes & {f["class_name"] for f in data["by_unit"][u].get("safety", [])}]
    return {
        "id": cand["id"], "name": cand["name"], "why": cand["why"], "classes": cand["safety_classes"],
        "units": hit, "records": len(hit), "compounds": dict(Counter(u.split("|")[0] for u in hit)),
        "label": dict(Counter(data["rows"][u]["label"] for u in hit)),
        "posted": sum(1 for u in hit if data["records"][u]["source"] == "posted"),
        "papers": sum(1 for u in hit if _pmid(data["records"][u])),
        "papers_in_study_records": sum(1 for u in hit if _pmid(data["records"][u]) in data["studies"]),
        "shown_in_the_record": len(shown),
        "relations": {c: sorted(r["class_name"] for r in data["safety"][c]["relations"] if r["class_name"] in classes)
                      for c in sorted({u.split("|")[0] for u in hit})},
    }


def context_comparison(data: dict) -> dict:
    """Compounds with a benefit result and a null or harm result among the 217: the same compound, two contexts."""
    by_compound: dict[str, list[dict]] = defaultdict(list)
    for r in data["outcomes"]["records"]:
        by_compound[r["compound"]].append(r)
    reach, table = [], []
    for compound in sorted(by_compound):
        recs = by_compound[compound]
        benefit = [r for r in recs if r["label"] == "benefit"]
        mine = [u for u in data["units"] if u.split("|")[0] == compound]
        if not benefit or not mine:
            continue
        diseases = {r["disease"] for r in benefit}
        other = [u for u in mine if u.split("|")[1] not in diseases]
        pop = [u for u in mine if "population_mismatch" in [data["by_unit"][u]["kind"], *data["by_unit"][u].get("also", [])]]
        table.append({"compound": compound, "benefit": len(benefit), "benefit_diseases": sorted(diseases),
                      "in_68": len(mine), "in_other_disease": len(other), "judged_population_mismatch": len(pop)})
        reach.extend(mine)
    return {"results": len(reach), "units": reach, "compounds": len(table), "table": table,
            "other_disease": sum(t["in_other_disease"] for t in table),
            "judged_population_mismatch": sum(t["judged_population_mismatch"] for t in table),
            "papers_in_study_records": sum(1 for u in reach if _pmid(data["records"][u]) in data["studies"]),
            "papers": sum(1 for u in reach if _pmid(data["records"][u]))}


# ── the page ─────────────────────────────────────────────────────────────────────

def _cell(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ")


def _kind_names(unit: str, data: dict) -> str:
    d = data["by_unit"][unit]
    return ", ".join([f"**{d['kind']}**", *d.get("also", [])])


def render(data: dict) -> str:
    s = summarise(data)
    n = s["units"]
    primary, reached = s["primary"], s["reached"]
    lines: list[str] = []
    w = lines.append
    w("# What could count against a compound: the harm-side inventory")
    w("")
    w("Item D5-inventory of `ACTION_POINTS.md`, prepared for decision 5 (what should be tested next). Generated by "
      "`scripts/atlas/eval/harm_side_inventory.py` from `data/atlas/harm_side_decisions.json` and the files named below; "
      "`--check` regenerates it byte for byte. **No scoring changes, no engine ran, and nothing here is a decision.**")
    w("")
    w("## The question")
    w("")
    w("The backtest could not tell the truth-value rule sets apart because the knowledge base stores almost only "
      "protective links: a null trial lowers nothing. This page asks, for each registry-drawn null or harm result that "
      "still keeps a protective route, what stored evidence would have pointed the other way.")
    w("")
    w("## Which results are meant")
    w("")
    total = len(data["records"])
    all_rows = data["rows"]
    kept = Counter(r["label"] for r in all_rows.values() if r["status"] == "route")
    w(f"The {total} registry-drawn results of `data/atlas/trial_outcomes.json` (sha256 `{data['sha'][:12]}`; the backtest "
      f"report `backtest_report.json` was made from this very file) are ranked with their own link hidden. "
      f"{sum(kept.values())} of them keep a route in the knowledge base after the hold-out: {kept['benefit']} benefit, "
      f"{kept['null']} null and {kept['harm']} harm. The {n} meant here are the {s['label'].get('null', 0)} null and "
      f"{s['label'].get('harm', 0)} harm results that keep a route, which is the number the brief gave: "
      f"**{n}, reproduced**. They are {s['trials']} trials, {s['pairs']} compound-disease pairs and {s['compounds']} compounds "
      f"(a trial that tests two compounds, or is read under two diseases, gives two results).")
    w("")
    w(f"Every route they keep is protective ({'checked: all' if s['all_protective'] else 'NOT all'} {n} units hold "
      f"only protective routes), which is the problem. The routes are of these kinds:")
    w("")
    w("| route kept | results |")
    w("|---|---|")
    for k, v in sorted(s["route"].items(), key=lambda kv: (-kv[1], kv[0])):
        w(f"| {k} | {v} |")
    w("")
    w(f"The results come from {s['source'].get('posted results', 0)} posted registry results and "
      f"{s['source'].get('linked abstract', 0)} linked abstracts; {s['paper_in_study_records']} of the {s['papers']} "
      f"that come from a paper are among the papers of `study_records.json`.")
    w("")
    w("## How each was decided")
    w("")
    w(f"A reader ({data['decisions']['reader']}, {data['decisions']['date']}) read the record of each result (the trial, "
      f"the comparison, the primary outcome, the quoted result and the notes of the two readers of the trial) and the "
      f"relations of the compound in `safety.json`, and for a biomarker route the population and dose of the trial it "
      f"rests on (`biomarkers_cvd.json`, `layers_risks.json`). The judgement is stored with a one-sentence reason in "
      f"`data/atlas/harm_side_decisions.json`; no word list or pattern decided any of them. This script checks that the "
      f"{n} decisions are exactly the {n} units above, that a harm label goes with `harm_trial` and no other, and that every "
      f"safety finding quoted is a relation of that compound in `safety.json`.")
    w("")
    for rule in data["decisions"]["how_the_kind_was_chosen"]:
        w(f"- {rule}")
    w("")
    w(f"{s['basis'].get('record', 0)} decisions rest on the record alone. {s['basis'].get('record+trial', 0)} need a "
      f"population or design that the record does not state and were taken from the trial's identity: they are marked "
      f"`record+trial` in the table and are the first to check.")
    w("")
    w("## Count per kind")
    w("")
    w(f"`First` is the one kind chosen for the result; `also` counts the results where the kind applies as well; `reached` "
      f"is the two together. The null trial itself reaches all {n} by construction (each is a null or harm result), so "
      f"the column that says something is `first`.")
    w("")
    w("| kind | what stored evidence of this kind would be | first | also | reached |")
    w("|---|---|---|---|---|")
    for k in KINDS:
        first = primary.get(k, 0)
        also = reached.get(k, 0) - first
        shown = n if k == "null_trial" else reached.get(k, 0)
        w(f"| `{k}` | {KIND_TEXT[k]} | {first} | {also} | {shown} |")
    w(f"| total | | {sum(primary.values())} | | |")
    w("")
    w("What the counts say:")
    w("")
    mism = sum(primary.get(k, 0) for k in ("population_mismatch", "dose_formulation_mismatch", "endpoint_mismatch"))
    w(f"- {primary.get('null_trial', 0)} of the {n} are null trials that sit in the route's own population, at a usual dose, "
      f"on a clinical event: stored as a link against the route, each would count directly. {primary.get('harm_trial', 0)} "
      f"are harm trials.")
    w(f"- {mism} are results whose context differs from what the route rests on ({primary.get('population_mismatch', 0)} "
      f"population, {primary.get('dose_formulation_mismatch', 0)} dose or formulation, "
      f"{primary.get('endpoint_mismatch', 0)} endpoint). A stored null link would be wrong for them if it were not "
      f"qualified by that context: a null in dialysis patients is no evidence about a blood-pressure route in primary "
      f"hypertension.")
    w(f"- {primary.get('safety_finding', 0)} are best described by a finding `safety.json` already holds; "
      f"{reached.get('safety_finding', 0)} are reached by one if the also column is counted. `safety.json` holds "
      f"relations for {s['with_a_safety_relation']} of the {s['compounds']} compounds, but the findings are "
      f"conditions and co-medications of a patient and they enter a ranking only with a `patient` block "
      f"(`atlas_safety_facts.metta` is loaded for no other request); a ranking without a patient sees none of them.")
    w("")
    w("## Compounds with the most such results")
    w("")
    w("| compound | results | first kinds |")
    w("|---|---|---|")
    ranked = sorted(s["compound_counts"].items(), key=lambda kv: (-kv[1], kv[0]))
    for c, count in ranked[:10]:
        kinds = ", ".join(f"{k} {v}" for k, v in sorted(s["per_compound"][c].items(), key=lambda kv: (-kv[1], kv[0])))
        w(f"| {c} | {count} | {kinds} |")
    w("")
    w(f"The other {len(ranked) - 10} compounds have {sum(v for _, v in ranked[10:])} results between them.")
    w("")
    w("## All results")
    w("")
    w("`kind` is the first kind (bold) and the others that fit; `route` is what the knowledge base keeps for the compound "
      "and the disease; `basis` is `record` or `record+trial` (see above). Quoted numbers are those of the record.")
    w("")
    w("| # | compound | disease | trial | label | route | kind | basis | reason |")
    w("|---|---|---|---|---|---|---|---|---|")
    for i, u in enumerate(sorted(data["units"]), 1):
        compound, disease, nct = u.split("|")
        d = data["by_unit"][u]
        reason = d["reason"] + (f" *Caveat: {d['caveat']}*" if d.get("caveat") else "")
        route = " + ".join(ROUTE_TEXT[k] for k in _routes(data["rows"][u]))
        w(f"| {i} | {compound} | {disease} | {nct} | {data['rows'][u]['label']} | {route} | {_cell(_kind_names(u, data))} "
          f"| {d['basis']} | {_cell(reason)} |")
    w("")
    w("## Proposal (the author's, not a decision)")
    w("")
    w("Decision 5 is the owners'. What follows is one reading of the table above, with the numbers the data gives. Each "
      "item says which of the 68 it would reach and what would have to be read to feed it; none of it is built.")
    w("")
    a_units, b_units = (set(h["units"]) for h in s["harm_outcomes"])
    c_units = set(s["context"]["units"])
    w(f"In short: **A** reaches {len(a_units)} of the {n}, **B** {len(b_units)}, **C** {len(c_units)}. A and B share "
      f"{len(a_units & b_units)} results; C shares {len(c_units & a_units)} with A and {len(c_units & b_units)} with B. "
      f"Together they reach {len(a_units | b_units | c_units)} of the {n}.")
    w("")
    for i, h in enumerate(s["harm_outcomes"], 1):
        letter = "AB"[i - 1]
        comps = ", ".join(f"{c} {v}" for c, v in sorted(h["compounds"].items(), key=lambda kv: (-kv[1], kv[0])))
        w(f"### {letter}. Harm outcome: {h['name']}")
        w("")
        w(f"- **Why.** {h['why']}")
        w(f"- **Reaches {h['records']} of the {n}** ({comps}); {h['label'].get('null', 0)} null and "
          f"{h['label'].get('harm', 0)} harm results. The `safety.json` classes counted are "
          f"{', '.join('`' + c + '`' for c in h['classes'])}.")
        w(f"- **Already in a record:** {h['shown_in_the_record']} of these {h['records']} show the outcome in their own "
          f"quoted result or in the safety finding of the decision.")
        w(f"- **What would feed it.** The adverse-event or safety result of each trial, which the records do not carry (they "
          f"hold the primary outcome only): {h['posted']} of the {h['records']} have posted registry results with an "
          f"adverse-event section to read, and {h['papers']} come from a paper "
          f"({h['papers_in_study_records']} of those papers are among the 195 of `study_records.json`).")
        w("- **What it would make possible.** A protective and a harmful value that both move with a trial, so a null or "
          "harm trial can lower a compound's score through a harm link and the rule sets can be compared on whether "
          "the harmful side is read as evidence of absence or of harm.")
        w("")
    c = s["context"]
    w("### C. Trial-context comparison: the same compound, helping in one setting and null in another")
    w("")
    w(f"- **Why.** {c['compounds']} compounds of the {n} also have a benefit result among the {total} registry-drawn results, "
      f"so the same compound is both protective and null in the data we hold. Today every rule set gives such a compound "
      f"one score whichever trial is asked about, because its route does not carry the trial's population or dose; the "
      f"comparison can be made once a link carries its context, and it asks whether a rule set can keep a compound "
      f"protective where it helped and not where it did not.")
    w(f"- **Reaches {c['results']} of the {n}**; {c['other_disease']} of them are in a disease other than the one where the "
      f"compound's benefit result sits, and {c['judged_population_mismatch']} are results the reader judged a population "
      f"mismatch (first or also), which a context comparison would qualify.")
    w(f"- **What would feed it.** The population, dose and comparator of both results as structured fields. "
      f"`trial_outcomes.json` holds them only as the sentence of the comparison; `study_records.json` has a population "
      f"field for a paper, and {c['papers_in_study_records']} of the {c['papers']} papers behind these results are among "
      f"its records. The rest would need the same two-read extraction B2 used.")
    w("")
    w("| compound | benefit results | their disease | null or harm in the 68 | in another disease | judged population mismatch |")
    w("|---|---|---|---|---|---|")
    for t in sorted(c["table"], key=lambda t: (-t["in_68"], t["compound"])):
        w(f"| {t['compound']} | {t['benefit']} | {', '.join(t['benefit_diseases'])} | {t['in_68']} | "
          f"{t['in_other_disease']} | {t['judged_population_mismatch']} |")
    w("")
    w("### What this proposal does not show")
    w("")
    w("- The kinds are one reader's judgement of 68 records, 'first' being a choice between kinds that often both apply; "
      "a second independent read, as B2 had, has not been done.")
    w("- A harm link reaches a result only if the trial's harm outcome is read. None of the 68 records holds it today, "
      "apart from the few named under 'Already in a record'.")
    w("- Whether a harm or context link would separate the rule sets is untested; the backtest on the units that would "
      "carry it has not been run.")
    w("")
    return "\n".join(lines).rstrip("\n") + "\n"


# ── command line ─────────────────────────────────────────────────────────────────

def stale(data: dict, report: Path = REPORT) -> list[str]:
    if not Path(report).is_file() or Path(report).read_text(encoding="utf-8") != render(data):
        return [str(report)]
    return []


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--decisions", default=str(DECISIONS))
    ap.add_argument("--check", action="store_true",
                    help="write nothing; exit 1 if the page on disk is not what the data renders")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        data = load(Path(args.decisions))
    except InventoryError as exc:
        print(f"harm-side inventory failed: {exc}", file=sys.stderr)
        return 2
    report = Path(args.report)
    if args.check:
        differs = stale(data, report)
        if differs:
            print("not up to date: " + ", ".join(differs), file=sys.stderr)
            return 1
        print("up to date")
        return 0
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(render(data), encoding="utf-8")
    print(f"wrote {report} ({len(data['units'])} results)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
