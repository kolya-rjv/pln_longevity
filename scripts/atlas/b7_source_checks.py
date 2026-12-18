"""B7 source checks: does each cited paper support its link as stored (item B7-sources, docs/atlas_pln/ACTION_POINTS.md).

    python scripts/atlas/b7_source_checks.py            # write docs/atlas_pln/B7_SOURCE_CHECKS.md
    python scripts/atlas/b7_source_checks.py --check    # write nothing; exit 1 if the page or the data is out of step

What is read and what is judged
-------------------------------
* The list of links is not chosen here. It follows from the 56 observations of the B2 audit
  (`kb_observations` of data/atlas/study_records.json) and from what section B7 of docs/atlas_pln/EVIDENCE_REVIEW.md says
  was corrected and what was left. data/atlas/b7_source_checks.json classes every observation as open or closed, with the
  reason; this script checks that all 56 are classed, that the entries are exactly the links of the open ones, and that
  the copy of each stored link is still what study_records.json holds.
* The verdict, the quote and the proposal of each entry are a reader's, made from the paper (its full text in PubMed
  Central where there is one, its PubMed abstract otherwise). They are data, written by hand into the JSON file. No word
  list, pattern or score decides any of them. This script only checks their form and counts them.
* Every count on the page is computed here from the two files.

Nothing is applied: no link, note, truth value or record is changed by this script or by the data it reads.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

REPO = Path(__file__).resolve().parents[2]
DATA = REPO / "data" / "atlas" / "b7_source_checks.json"
STUDY_RECORDS = REPO / "data" / "atlas" / "study_records.json"
REPORT = REPO / "docs" / "atlas_pln" / "B7_SOURCE_CHECKS.md"

VERDICTS = ("supported", "supported_narrower", "not_supported")
VERDICT_TEXT = {"supported": "supported", "supported_narrower": "supported, narrower claim", "not_supported": "not supported"}
FITS = ("yes", "narrower", "no", "not_stated", "not_applicable")
FIT_TEXT = {"yes": "yes", "narrower": "narrower", "no": "**no**", "not_stated": "not stated", "not_applicable": "n/a"}
CHECKS = ("endpoint", "population", "arm", "number")
READ_TEXT = {"full_text": "full text", "abstract_only": "abstract only"}
QUESTIONS = ("endpoint", "full_text", "study_design", "follow_up")
STORED_KEYS = ("sign", "stv", "file", "source_kind", "category", "citation_role", "note")
KIND_TITLES = {
    "outcome_differs": "Outcome differs",
    "exposure_or_comparison": "Exposure or comparison",
    "interval_level": "Interval level",
    "evidence_kind": "Evidence kind",
    "paper_does_not_report_it": "Paper does not report the claim",
    "stated_for_the_opposite_change": "Opposite exposure change",
    "source_of_the_number": "Source of number",
}
QUOTE_LIMIT = 600  # characters; a sentence or one table row


class SourceCheckError(Exception):
    pass


def load(data_path: Path = DATA, records_path: Path = STUDY_RECORDS) -> dict:
    try:
        doc = json.loads(Path(data_path).read_text(encoding="utf-8"))
        records = json.loads(Path(records_path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise SourceCheckError(str(exc)) from exc
    problems = validate(doc, records)
    if problems:
        raise SourceCheckError("; ".join(problems[:12]) + (f"; and {len(problems) - 12} more" if len(problems) > 12 else ""))
    return {"doc": doc, "records": records}


def _key(entry: dict) -> tuple[str, str]:
    return entry["link"], entry["pmid"]


def stored_link(records: dict, link: str, pmid: str) -> Optional[dict]:
    """The link as study_records.json holds it, cut to the fields an entry copies."""
    for rec in records["records"]:
        if rec["pmid"] != pmid:
            continue
        for item in rec["links"]:
            if f"{item['from']}>{item['to']}" == link:
                out = {k: item.get(k) for k in STORED_KEYS}
                effect = item.get("kb_effect")
                out["number"] = ({k: effect.get(k) for k in ("measure", "value", "ci_low", "ci_high")} if effect else None)
                return out
    return None


def expected_links(records: dict, observation: dict) -> list[str]:
    """The links an open observation contributes: the one it names, else the links of its paper that carry a number."""
    if observation.get("link"):
        return [observation["link"]]
    rec = next(r for r in records["records"] if r["pmid"] == observation["pmid"])
    return [f"{item['from']}>{item['to']}" for item in rec["links"] if item.get("kb_effect")]


def validate(doc: dict, records: dict) -> list[str]:
    """Every way the data file can be out of step with the audit it rests on, or malformed."""
    problems: list[str] = []
    audit = records["kb_observations"]
    rows = doc["derivation"]["observations"]
    if len(rows) != len(audit):
        problems.append(f"{len(rows)} observations classed, the audit has {len(audit)}")
    open_pairs: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for i, row in enumerate(rows):
        if i >= len(audit):
            break
        obs = audit[i]
        if row.get("index") != i or row.get("pmid") != obs["pmid"] or row.get("kind") != obs["kind"]:
            problems.append(f"observation {i} is not the audit's ({obs['pmid']}, {obs['kind']})")
            continue
        if row.get("status") == "closed":
            if not row.get("reason") or row.get("links"):
                problems.append(f"closed observation {i} needs a reason and no links")
        elif row.get("status") == "open":
            if row.get("question") not in QUESTIONS or not row.get("reason"):
                problems.append(f"open observation {i} needs a question of {QUESTIONS} and a reason")
            if row.get("links") != expected_links(records, obs):
                problems.append(f"observation {i}: links {row.get('links')} are not {expected_links(records, obs)}")
            for link in row.get("links", []):
                open_pairs.setdefault((link, obs["pmid"]), []).append((obs["kind"], row.get("question")))
        else:
            problems.append(f"observation {i} has status {row.get('status')!r}")

    keys = [_key(e) for e in doc["entries"]]
    if len(keys) != len(set(keys)):
        problems.append("an entry is repeated")
    if set(keys) != set(open_pairs):
        missing = sorted(set(open_pairs) - set(keys))
        extra = sorted(set(keys) - set(open_pairs))
        problems.append(f"entries are not the links of the open observations: missing {missing}, extra {extra}")

    issues = set(doc["issues"])
    for entry in doc["entries"]:
        name = f"{entry['link']} ({entry['pmid']})"
        if entry["pmid"] not in doc["papers"]:
            problems.append(f"{name}: no paper record")
            continue
        if entry["stored"] != stored_link(records, entry["link"], entry["pmid"]):
            problems.append(f"{name}: the stored link is no longer what study_records.json holds")
        if [(o["observation"], o["question"]) for o in entry["open"]] != open_pairs.get(_key(entry), []):
            problems.append(f"{name}: the open questions are not those of its observations")
        if entry["verdict"] not in VERDICTS:
            problems.append(f"{name}: unknown verdict {entry['verdict']!r}")
        for check in CHECKS:
            got = entry["checks"].get(check, {})
            if got.get("fits") not in FITS or not got.get("finding"):
                problems.append(f"{name}: check {check} needs a value of {FITS} and a finding")
        if not entry.get("quote") or len(entry["quote"]) > QUOTE_LIMIT:
            problems.append(f"{name}: a quote of at most {QUOTE_LIMIT} characters is needed")
        if not entry.get("location"):
            problems.append(f"{name}: the quote has no location")
        if entry["verdict"] != "supported" and not (entry.get("proposal") and entry.get("paper_supports")):
            problems.append(f"{name}: a link not supported as stored needs what the paper supports and a proposal")
        if entry["verdict"] == "not_supported" and "no" not in {entry["checks"][c]["fits"] for c in CHECKS if c in entry["checks"]}:
            problems.append(f"{name}: 'not supported' without a check that says no")
        if entry["verdict"] == "supported" and "no" in {entry["checks"][c]["fits"] for c in CHECKS if c in entry["checks"]}:
            problems.append(f"{name}: 'supported' with a check that says no")
        if set(entry.get("issues", [])) - issues:
            problems.append(f"{name}: unknown issue {sorted(set(entry['issues']) - issues)}")
        if entry.get("certainty") not in ("firm", "judgement"):
            problems.append(f"{name}: certainty must be firm or judgement")
        if entry.get("certainty") == "judgement" and not entry.get("uncertain_because"):
            problems.append(f"{name}: a judgement needs its reason")
    for pmid, paper in doc["papers"].items():
        if paper.get("read") not in READ_TEXT:
            problems.append(f"paper {pmid}: read must be one of {tuple(READ_TEXT)}")
        if (paper.get("read") == "full_text") != bool(paper.get("pmcid")):
            problems.append(f"paper {pmid}: a full-text read needs a PubMed Central id, an abstract read has none")
    if set(doc["papers"]) != {e["pmid"] for e in doc["entries"]}:
        problems.append("the papers are not those of the entries")

    second = doc.get("second_read") or {}
    for row in second.get("entries", []):
        if (row["link"], row["pmid"]) not in set(keys):
            problems.append(f"second read of an unknown entry {row['link']} ({row['pmid']})")
        if row.get("verdict") not in VERDICTS:
            problems.append(f"second read of {row['link']}: unknown verdict")
            continue
        first = next((e for e in doc["entries"] if _key(e) == (row["link"], row["pmid"])), None)
        if first and first["verdict"] != row["verdict"]:
            if not (row.get("reason") and row.get("resolution")):
                problems.append(f"second read of {row['link']}: another verdict needs its reason and what was kept")
            if first.get("certainty") != "judgement":
                problems.append(f"{row['link']}: the two reads differ, so the verdict is a judgement")
    read_twice = {(r["link"], r["pmid"]) for r in second.get("entries", [])}
    not_read = {(r["link"], r["pmid"]) for r in second.get("not_read", [])}
    if second and (read_twice | not_read != set(keys) or read_twice & not_read):
        problems.append("the second read and its exceptions do not cover the entries exactly once")
    return problems


def summarise(data: dict) -> dict:
    doc = data["doc"]
    entries = doc["entries"]
    papers = doc["papers"]
    rows = doc["derivation"]["observations"]
    by_kind: dict[str, dict] = {}
    for row in rows:
        k = by_kind.setdefault(row["kind"], {"observations": 0, "open": 0, "closed": 0, "pairs": set()})
        k["observations"] += 1
        k[row["status"]] += 1
        k["pairs"].update((link, row["pmid"]) for link in row["links"])
    verdict_by_read = Counter((e["verdict"], papers[e["pmid"]]["read"]) for e in entries)
    summary = {
        "observations": len(rows),
        "open_observations": sum(r["status"] == "open" for r in rows),
        "closed_observations": sum(r["status"] == "closed" for r in rows),
        "entries": len(entries),
        "links": len({e["link"] for e in entries}),
        "papers": len(papers),
        "papers_by_read": Counter(p["read"] for p in papers.values()),
        "entries_by_read": Counter(papers[e["pmid"]]["read"] for e in entries),
        "verdicts": Counter(e["verdict"] for e in entries),
        "verdict_by_read": verdict_by_read,
        "by_kind": {k: {**v, "pairs": len(v["pairs"])} for k, v in by_kind.items()},
        "by_question": Counter(q for e in entries for q in sorted({o["question"] for o in e["open"]})),
        "issues": Counter(i for e in entries for i in e["issues"]),
        "issues_by_verdict": Counter((i, e["verdict"]) for e in entries for i in e["issues"]),
        "proposals": sum(bool(e.get("proposal")) for e in entries),
        "judgement": sum(e["certainty"] == "judgement" for e in entries),
        "still_open": sum(bool(e.get("still_open")) for e in entries),
        "own_result": sum(bool(e.get("paper_own_result")) for e in entries),
        "checks": {c: Counter(e["checks"][c]["fits"] for e in entries) for c in CHECKS},
    }
    second = doc.get("second_read") or {}
    if second.get("entries"):
        first = {_key(e): e for e in entries}
        same = [r for r in second["entries"] if r["verdict"] == first[(r["link"], r["pmid"])]["verdict"]]
        summary["second"] = {
            "read": len(second["entries"]),
            "not_read": len(second.get("not_read", [])),
            "same_verdict": len(same),
            "pairs": Counter((first[(r["link"], r["pmid"])]["verdict"], r["verdict"]) for r in second["entries"]),
            "checks_same": {c: sum(r["checks"].get(c) == first[(r["link"], r["pmid"])]["checks"][c]["fits"]
                                   for r in second["entries"]) for c in CHECKS},
        }
    return summary


# ---------------------------------------------------------------- the page

def _cell(text) -> str:
    return str(text if text is not None else "").replace("|", "\\|").replace("\n", " ")


def _number(stored: dict) -> str:
    n = stored.get("number")
    if not n or n.get("value") is None:
        return "no number"
    text = f"{n['value']:g}"
    if n.get("ci_low") is not None and n.get("ci_high") is not None:
        text += f" ({n['ci_low']:g}-{n['ci_high']:g})"
    return f"{n.get('measure') or 'effect'} {text}"


def _paper(doc: dict, pmid: str) -> str:
    paper = doc["papers"][pmid]
    name = paper.get("trial") or f"{paper['journal']} {paper['year']}"
    return f"{name}, [PMID {pmid}](https://pubmed.ncbi.nlm.nih.gov/{pmid}/)"


def _table(header: list[str], rows: list[list], align: Optional[str] = None) -> list[str]:
    out = ["| " + " | ".join(header) + " |",
           "|" + "|".join((":" if (align or "")[i:i + 1] != "r" else "") + "---" + (":" if (align or "")[i:i + 1] == "r" else "")
                          for i in range(len(header))) + "|"]
    out += ["| " + " | ".join(_cell(c) for c in row) + " |" for row in rows]
    return out


def render(data: dict) -> str:
    doc = data["doc"]
    s = summarise(data)
    entries = doc["entries"]
    papers = doc["papers"]
    v = s["verdicts"]
    num = {_key(e): i + 1 for i, e in enumerate(entries)}
    L: list[str] = []
    A = L.append

    A("# B7 source checks: what each cited paper supports")
    A("")
    A(f"**Status: a reading for decision 1.** Item B7-sources of the [action points](ACTION_POINTS.md), read on {doc['read_on']}. "
      "Nothing is applied: no link, note, truth value or record was changed, and every proposal below waits for the owners' "
      "decision on which outcomes and populations can support a claim. The reading was made by a language model (Claude) "
      "and no person has checked it; the quotes and their places are given so that each verdict can be checked against the paper.")
    A("")
    A("This page is generated by `python scripts/atlas/b7_source_checks.py` from `data/atlas/b7_source_checks.json` and "
      "`data/atlas/study_records.json`. The verdicts, quotes and proposals are a reader's and live in the first file; edit "
      "that file, or the script, and not this page.")
    A("")
    A("## In short")
    A("")
    A(f"- The [B2 audit](STUDY_RECORDS.md#what-the-reading-turned-up-about-the-knowledge-base) made {s['observations']} "
      f"observations. The [B7 review](EVIDENCE_REVIEW.md) closed {s['closed_observations']} of them with a correction and "
      f"left {s['open_observations']} with a question. Those {s['open_observations']} concern **{s['entries']} link-paper "
      f"pairs** ({s['links']} links, {s['papers']} papers).")
    A(f"- **Verdicts:** {v['supported']} supported as stored, {v['supported_narrower']} supported with a narrower claim, "
      f"{v['not_supported']} not supported as stored.")
    A(f"- **What was read:** the full text for {s['papers_by_read']['full_text']} papers ({s['entries_by_read']['full_text']} "
      f"pairs), all that PubMed Central holds; the PubMed abstract only for the other {s['papers_by_read']['abstract_only']} "
      f"papers ({s['entries_by_read']['abstract_only']} pairs), marked as such in every table.")
    A(f"- **The usual finding is not a wrong paper but a narrower one.** In {s['issues']['has_the_disease']} pairs the "
      f"participants already had the link's disease, so the result is about its course and not its onset; in "
      f"{s['issues']['death_for_occurrence']} the stored number is for death where the link is for occurrence; in "
      f"{s['issues']['subtype']} it is for one kind or site of the outcome; in {s['issues']['composite']} for a composite.")
    A(f"- **The paper often has a closer result than the stored one.** {s['own_result']} entries name the paper's own "
      "result for the link's outcome, with its number.")
    A(f"- {s['proposals']} entries carry a proposal; {s['judgement']} verdicts are marked as a judgement that could go the "
      f"other way; {s['still_open']} entries carry a question this check could not close, or a note on units for B1.")
    if "second" in s:
        sec = s["second"]
        A(f"- **A second, independent read** of {sec['read']} of the {s['entries']} pairs gave the same verdict in "
          f"{sec['same_verdict']}. The other {sec['read'] - sec['same_verdict']} are kept as first read and are among the "
          "least certain.")
    A("")

    A("## How the list was derived")
    A("")
    A(doc["derivation"]["rule"])
    A("")
    rows = []
    for kind, title in KIND_TITLES.items():
        k = s["by_kind"].get(kind)
        if k:
            rows.append([title, k["observations"], k["closed"], k["open"], k["pairs"]])
    rows.append(["**All**", s["observations"], s["closed_observations"], s["open_observations"],
                 f"**{s['entries']}** distinct"])
    L += _table(["Category of the audit", "Observations", "Closed by the review", "Left open", "Link-paper pairs"], rows, "lrrrr")
    A("")
    A("A pair can be open under two categories (a number for another outcome, stated for the opposite change), so the last "
      "column does not add up to the total. By the kind of question left open, counting a pair once per kind: "
      + ", ".join(f"{doc['derivation']['questions'][q]} ({s['by_question'][q]})" for q in QUESTIONS if s["by_question"][q]) + ".")
    A("")
    A("Closed, and so not on the list:")
    A("")
    for row in doc["derivation"]["observations"]:
        if row["status"] == "closed":
            A(f"- PMID {row['pmid']}, {KIND_TITLES[row['kind']].lower()}: {row['reason']}")
    A("")
    A("COMPASS, PEGASUS and MENSA are closed as source questions (the note now says what the trial did) but remain cases for "
      "decision 1: a combination arm and a choice of dose.")
    A("")

    A("## The verdicts")
    A("")
    for name in VERDICTS:
        A(f"- **{VERDICT_TEXT[name].capitalize()}.** {doc['verdicts'][name]}")
    A("")
    L += _table(["Verdict", "Full text read", "Abstract only", "All"],
                [[VERDICT_TEXT[name], s["verdict_by_read"][(name, "full_text")], s["verdict_by_read"][(name, "abstract_only")],
                  v[name]] for name in VERDICTS]
                + [["**All**", s["entries_by_read"]["full_text"], s["entries_by_read"]["abstract_only"], s["entries"]]], "lrrr")
    A("")
    A("Each verdict rests on four checks. How they came out over the pairs:")
    A("")
    L += _table(["Check", "As the link has it", "Narrower", "Another thing", "Not stated", "Does not apply"],
                [[c.capitalize() if c != "arm" else "Arm and comparator"] + [s["checks"][c][f] for f in FITS] for c in CHECKS],
                "lrrrrr")
    A("")
    A("What makes a claim narrower, or the link unsupported (a pair can have several):")
    A("")
    L += _table(["What was found", "Pairs", "of them not supported"],
                [[doc["issues"][i], n, s["issues_by_verdict"][(i, "not_supported")] or ""]
                 for i, n in sorted(s["issues"].items(), key=lambda kv: (-kv[1], kv[0]))], "lrr")
    A("")

    A("## The table")
    A("")
    A("One row per link and paper, in the order of the audit. The quote is one sentence or one table row of the paper, "
      "verbatim; `[...]` marks words left out. 'Abstract only' means the paper is not in PubMed Central.")
    A("")
    rows = []
    for e in entries:
        paper = papers[e["pmid"]]
        rows.append([num[_key(e)], f"`{e['link']}`", _paper(doc, e["pmid"]), READ_TEXT[paper["read"]],
                     f"**{VERDICT_TEXT[e['verdict']]}**", e.get("paper_supports") or "the link as stored",
                     f"\"{e['quote']}\" ({e['location']})", e.get("proposal") or "none"])
    L += _table(["#", "Link", "Paper", "Read", "Verdict", "What the paper supports", "Quote and where", "Proposal"], rows, "r")
    A("")

    A("## The four checks per link")
    A("")
    A("For each pair: what is stored, and whether the endpoint, the population, the arm with its comparator and the number in "
      "the paper are those of the link.")
    A("")
    rows = []
    for e in entries:
        st = e["stored"]
        c = e["checks"]
        rows.append([num[_key(e)], f"`{e['link']}`",
                     f"{st['sign']}, stv {st['stv'][0]:g} {st['stv'][1]:g}; {_number(st)}"
                     + (f"; {st['citation_role'].replace('_', ' ')}" if st.get("citation_role") else "")]
                    + [f"{FIT_TEXT[c[k]['fits']]}: {c[k]['finding']}" for k in CHECKS]
                    + [e.get("paper_own_result") or ""])
    L += _table(["#", "Link", "Stored", "Endpoint", "Population", "Arm and comparator", "Number", "The paper's own result"], rows, "r")
    A("")

    A("## Where the verdict is least certain")
    A("")
    A(f"{s['judgement']} verdicts depend on a judgement that the paper cannot settle. Most of them turn on decision 1 itself.")
    A("")
    for e in entries:
        if e["certainty"] == "judgement":
            A(f"- **{num[_key(e)]}. `{e['link']}`** ({_paper(doc, e['pmid'])}), {VERDICT_TEXT[e['verdict']]}: {e['uncertain_because']}")
    A("")

    A("## Still open after this check")
    A("")
    A("Questions this check could not close, mostly because the full text is not in PubMed Central, and notes on unit and "
      "direction that item B1 needs before a marker link is graded from its number:")
    A("")
    for e in entries:
        if e.get("still_open"):
            A(f"- **{num[_key(e)]}. `{e['link']}`** ({_paper(doc, e['pmid'])}): {e['still_open']}")
    A("")

    second = doc.get("second_read") or {}
    if "second" in s:
        sec = s["second"]
        A("## A second, independent read")
        A("")
        A(second["how"])
        A("")
        A(f"- Same verdict: **{sec['same_verdict']} of {sec['read']}**.")
        A("- Same value of each check: " + ", ".join(f"{c} {sec['checks_same'][c]} of {sec['read']}" for c in CHECKS) + ".")
        A(f"- Not read a second time: {sec['not_read']} pairs ("
          + ", ".join(f"`{r['link']}`" for r in second.get("not_read", [])) + "). " + second.get("not_read_reason", ""))
        A("")
        if second.get("checks_note"):
            A(second["checks_note"])
            A("")
        L += _table(["First read", "Second read", "Pairs"],
                    [[VERDICT_TEXT[a], VERDICT_TEXT[b], n] for (a, b), n in sorted(
                        sec["pairs"].items(), key=lambda kv: (VERDICTS.index(kv[0][0]), VERDICTS.index(kv[0][1])))], "llr")
        A("")
        first = {_key(e): e for e in entries}
        differ = [r for r in second["entries"] if r["verdict"] != first[(r["link"], r["pmid"])]["verdict"]]
        if differ:
            A("Where the two reads differ, and what was kept:")
            A("")
            L += _table(["#", "Link", "First read", "Second read", "The second reader's reason", "Kept"],
                        [[num[(r["link"], r["pmid"])], f"`{r['link']}`", VERDICT_TEXT[first[(r["link"], r["pmid"])]["verdict"]],
                          VERDICT_TEXT[r["verdict"]], r.get("reason") or "", r.get("resolution") or ""] for r in differ], "r")
            A("")

    A("## The papers")
    A("")
    A("According to PubMed, with the population and the comparison as read. The DOI links go to the publishers.")
    A("")
    rows = []
    for pmid, paper in papers.items():
        doi = f"[{paper['doi']}](https://doi.org/{paper['doi']})" if paper.get("doi") else "none in PubMed"
        rows.append([f"[{pmid}](https://pubmed.ncbi.nlm.nih.gov/{pmid}/)", paper.get("trial") or "", f"{paper['journal']} {paper['year']}",
                     doi, READ_TEXT[paper["read"]] + (f" ({paper['pmcid']})" if paper.get("pmcid") else ""),
                     paper["population"], paper["arm"]])
    L += _table(["PMID", "Study", "Journal", "DOI", "Read", "Population", "Arm and comparison"], rows)
    A("")

    A("## Regenerating")
    A("")
    A("```sh")
    A("python scripts/atlas/b7_source_checks.py            # write this page")
    A("python scripts/atlas/b7_source_checks.py --check    # exit 1 if the page or the data is out of step")
    A("pytest tests/test_atlas_b7_source_checks.py")
    A("```")
    A("")
    A("`--check` also fails when a stored link in `data/atlas/study_records.json` no longer matches the copy an entry was "
      "judged against, so a verdict cannot outlive the link it was made for.")
    A("")
    return "\n".join(L)


def stale(data: dict, report: Path = REPORT) -> list[str]:
    if not Path(report).is_file() or Path(report).read_text(encoding="utf-8") != render(data):
        return [str(report)]
    return []


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--records", default=str(STUDY_RECORDS))
    ap.add_argument("--check", action="store_true",
                    help="write nothing; exit 1 if the page on disk is not what the data renders")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        data = load(Path(args.data), Path(args.records))
    except SourceCheckError as exc:
        print(f"b7 source checks failed: {exc}", file=sys.stderr)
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
    print(f"wrote {report} ({len(data['doc']['entries'])} link-paper pairs)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
