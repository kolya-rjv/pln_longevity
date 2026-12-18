#!/usr/bin/env python3
"""ITP cohort sizes: the group sizes the Interventions Testing Program papers state (docs/atlas_pln/ITP_COHORTS.md).

DrugAge marks 164 rows from 15 publications as ITP. A row is one compound at one dose and starting age in one sex.
For each row two independent readers recorded, from the paper, how many mice were in the treated group and in its
control group, pooled over the three sites and per site, each count with the passage it was read from. A cell the
paper does not state is absent. The readings were made by a model (the standing rule of this repository: free text
is read by the model, never by regular expressions). This script never reads a paper and never fills a cell. It does
the mechanical parts:

    (no command)   the blank review sheet as CSV on stdout, as before:  python scripts/atlas/itp_cohorts.py > build/itp_cohorts.csv
    sheet --filled the same sheet with the sizes the two readings agree on
    assemble       (one-off) put the two readers' files and the paper metadata into data/atlas/itp_cohorts.json
    compare        recompute, inside the JSON, what the two readings agree on
    fetch          the papers' text from PubMed Central into a directory outside the repository (only ids are sent)
    check          generic checks of the JSON; with --texts DIR also that every quote is a passage of the paper
    render         docs/atlas_pln/ITP_COHORTS.md, every number generated from the JSON

    python scripts/atlas/itp_cohorts.py compare [--check]
    python scripts/atlas/itp_cohorts.py check   [--texts DIR]
    python scripts/atlas/itp_cohorts.py render  [--check]

Nothing here changes a truth value, a `.metta` file or the ranker. The sizes are data for decisions 2 to 4 of
docs/atlas_pln/ACTION_POINTS.md; whether and how they become weights is not decided.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Iterator, Optional

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data" / "atlas" / "itp_cohorts.json"
DOC = ROOT / "docs" / "atlas_pln" / "ITP_COHORTS.md"
DRUGAGE = ROOT / "data" / "drugage" / "dataset.zip"

SCHEMA = "atlas-itp-cohorts/1"
EUTILS = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"
USER_AGENT = "pln-atlas-evidence/1 (public-data client; no contact address configured)"

SHEET_FIELDS = ["pubmed_id", "compound_name", "species", "strain", "gender", "age_at_initiation", "dosage",
                "treatment_duration"]
GROUPS = ("treated", "control")
SCOPES = ("pooled", "TJL", "UM", "UT")
SITES = SCOPES[1:]
READERS = ("first", "second")
DEFINITIONS = {
    "entered": "mice entered into, enrolled in or assigned to the group",
    "analysed": "the count given with the survival statistics",
    "deaths": "the number that died",
    "unspecified": "an N the paper does not explain",
}
STATUSES = ("agree", "differ", "first_only", "second_only")


# ── the sheet ───────────────────────────────────────────────────────────────────────────────────────────────────

def sheet_rows() -> list[dict]:
    """The ITP rows of the DrugAge export, with the row id the review sheet uses."""
    with zipfile.ZipFile(DRUGAGE) as archive:
        rows = csv.DictReader(io.StringIO(archive.read("drugage.csv").decode("utf-8-sig")))
        return [{"row_id": f"DrugAgeRow_{i}", **{k: row[k] for k in SHEET_FIELDS}}
                for i, row in enumerate(rows) if row["ITP"].strip().lower() == "yes"]


def write_sheet(out, filled: Optional[dict] = None) -> None:
    writer = csv.writer(out)
    writer.writerow(["row_id", *SHEET_FIELDS, "paper", "cohort_id", "treated_n", "control_id", "control_n",
                     "count_definition", "table_or_page"])
    by_id = {r["row_id"]: r for r in filled["rows"]} if filled else {}
    for row in sheet_rows():
        cells = [""] * 6
        rec = by_id.get(row["row_id"])
        if rec:
            t, c = rec["cells"].get("treated.pooled"), rec["cells"].get("control.pooled")
            first = rec["readings"]["first"]
            cells = [first.get("treated_group", "") if t else "",
                     final(t) if final(t) is not None else "",
                     first.get("control_group", "") if c else "",
                     final(c) if final(c) is not None else "",
                     "; ".join(sorted({d for x in (t, c) if x for d in x["definitions"] if d})),
                     "; ".join(dict.fromkeys(x["where"] for x in (t, c) if x and x.get("where")))]
        writer.writerow([row["row_id"], *(row[k] for k in SHEET_FIELDS),
                         f"https://pubmed.ncbi.nlm.nih.gov/{row['pubmed_id']}/", *cells])


# ── the papers' text ────────────────────────────────────────────────────────────────────────────────────────────

def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text or "").strip()


def _grid(rows: list[list[tuple[str, int, int]]]) -> list[list[str]]:
    """Table rows of (text, rowspan, colspan) as a rectangle, a spanning cell repeated in every place it covers."""
    out, carry = [], {}
    for r in rows:
        line, col, cells = [], 0, list(r)
        while cells or col in carry:
            if col in carry:
                text, left = carry[col]
                line.append(text)
                if left > 1:
                    carry[col] = (text, left - 1)
                else:
                    del carry[col]
                col += 1
                continue
            text, rowspan, colspan = cells.pop(0)
            for _ in range(colspan):
                line.append(text)
                if rowspan > 1:
                    carry[col] = (text, rowspan - 1)
                col += 1
        out.append(line)
    return out


def jats_to_text(xml: str) -> str:
    """A PubMed Central article (JATS XML) as plain text: one paragraph per line, a table row as `| a | b |`."""
    import xml.etree.ElementTree as ET

    def itext(el) -> str:
        return _norm("".join(el.itertext())) if el is not None else ""

    def span(el, key: str) -> int:
        try:
            return max(1, int(el.get(key, "1")))
        except ValueError:
            return 1

    out: list[str] = []

    def table(tw) -> None:
        out.append("\n[TABLE] " + itext(tw.find("label")) if tw.find("label") is not None else "\n[TABLE]")
        if tw.find("caption") is not None:
            out.append("Caption: " + itext(tw.find("caption")))
        for t in tw.iter("table"):
            rows = [[(itext(c), span(c, "rowspan"), span(c, "colspan")) for c in tr if c.tag in ("td", "th")]
                    for tr in t.iter("tr")]
            out.append("\n".join("| " + " | ".join(r) + " |" for r in _grid(rows)))
        if tw.find(".//graphic") is not None and tw.find(".//table") is None:
            out.append("(table is an image in PMC; no text)")
        for foot in tw.iter("table-wrap-foot"):
            out.append("Table footnotes: " + itext(foot))
        out.append("[/TABLE]\n")

    def handle(ch, depth: int) -> None:
        if ch.tag == "table-wrap":
            table(ch)
        elif ch.tag == "fig":
            out.append("\n[FIGURE] " + itext(ch) + "\n")
        elif ch.tag == "supplementary-material":
            out.append("\n[SUPPLEMENT, file not read] " + itext(ch) + "\n")
        elif ch.tag in ("table-wrap-group", "fig-group", "boxed-text", "list", "list-item", "disp-quote",
                        "floats-group", "app", "app-group", "back", "notes"):
            walk(ch, depth)
        elif ch.tag in ("ref-list", "ack", "fn-group", "glossary"):
            pass
        elif ch.tag != "label" and itext(ch):
            out.append(itext(ch) + "\n")

    def walk(el, depth: int = 0) -> None:
        for ch in el:
            if ch.tag == "sec":
                walk(ch, depth + 1)
            elif ch.tag == "title":
                out.append("\n" + "#" * max(1, depth + 1) + " " + itext(ch) + "\n")
            elif ch.tag == "p":
                inner = [x for x in ch if x.tag in ("table-wrap", "fig", "supplementary-material")]
                for x in inner:
                    handle(x, depth)
                for x in inner:
                    ch.remove(x)
                if itext(ch):
                    out.append(itext(ch) + "\n")
            else:
                handle(ch, depth)

    root = ET.fromstring(xml)
    art = root.find(".//article")
    art = root if art is None else art
    out.append("TITLE: " + itext(art.find(".//article-title")))
    for ab in art.iter("abstract"):
        out.append("\n# Abstract\n")
        out.append(itext(ab) + "\n")
    if art.find("body") is None:
        out.append("(no body in XML)")
    else:
        walk(art.find("body"))
    if art.find("back") is not None:
        walk(art.find("back"))
    if art.find("floats-group") is not None:
        out.append("\n# Floats (figures and tables placed at the end by PMC)\n")
        walk(art.find("floats-group"))
    return "\n".join(out)


def text_sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]


def cmd_fetch(args) -> int:
    """Fetch what PubMed Central gives out as XML. Papers read from a PMC page are not fetched again."""
    import httpx

    doc = load()
    args.texts.mkdir(parents=True, exist_ok=True)
    if ROOT in args.texts.resolve().parents:
        print("refusing to write the papers' text inside the repository", file=sys.stderr)
        return 2
    for pmid, paper in doc["papers"].items():
        target = args.texts / f"{pmid}.txt"
        if paper["source"]["kind"] != "pmc_xml":
            print(f"{pmid}: read from {paper['source']['kind']}, not fetched")
            continue
        if target.exists() and not args.refresh:
            continue
        params = {"db": "pmc", "id": paper["pmcid"].removeprefix("PMC"), "retmode": "xml"}
        response = httpx.get(EUTILS, params=params, headers={"User-Agent": USER_AGENT}, timeout=60)
        response.raise_for_status()
        text = jats_to_text(response.text)
        target.write_text(text, encoding="utf-8")
        same = "same text as read" if text_sha(text) == paper["source"]["text_sha"] else "TEXT DIFFERS from the one read"
        print(f"{pmid}: {len(text)} characters, {same}")
        time.sleep(0.4)
    return 0


# ── the comparison ──────────────────────────────────────────────────────────────────────────────────────────────

def cell_keys() -> Iterator[tuple[str, str, str]]:
    for g in GROUPS:
        for s in SCOPES:
            yield f"{g}.{s}", g, s


def compare_row(first: dict, second: dict, reviews: dict, row_id: str) -> dict:
    """The cells either reader filled: both values, whether they agree, the agreed value, and my third look."""
    cells = {}
    for key, g, s in cell_keys():
        a, b = first.get(g, {}).get(s), second.get(g, {}).get(s)
        if a is None and b is None:
            continue
        if a is not None and b is not None:
            status = "agree" if a["n"] == b["n"] else "differ"
        else:
            status = "first_only" if a is not None else "second_only"
        cell: dict[str, Any] = {"status": status, "first": a and a["n"], "second": b and b["n"],
                                "definitions": [a and a["definition"], b and b["definition"]]}
        lead = a or b
        if status == "agree":
            cell["value"] = a["n"]
        cell["quote"], cell["where"] = lead["quote"], lead["where"]
        if lead.get("source"):
            cell["source"] = lead["source"]
        review = reviews.get(f"{row_id}.{key}")
        if review is not None:
            cell["review"] = review
        cells[key] = cell
    return cells


def final(cell: Optional[dict]) -> Optional[int]:
    """The size to use: what both readings agree on, else what the third look settled (it may settle on nothing)."""
    if not cell:
        return None
    if cell["status"] == "agree":
        return cell["value"]
    return (cell.get("review") or {}).get("value")


def compared(doc: dict) -> dict:
    out = json.loads(json.dumps(doc))
    for row in out["rows"]:
        row["cells"] = compare_row(row["readings"]["first"], row["readings"]["second"], out.get("reviews", {}),
                                   row["row_id"])
    return out


def load(path: Path = DATA) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def dump(doc: dict) -> str:
    return json.dumps(doc, indent=1, ensure_ascii=False) + "\n"


def cmd_compare(args) -> int:
    doc = load()
    new = dump(compared(doc))
    if args.check:
        if new != DATA.read_text(encoding="utf-8"):
            print("the comparison stored in the JSON is not what its readings give; run compare", file=sys.stderr)
            return 1
        return 0
    DATA.write_text(new, encoding="utf-8")
    return 0


def cmd_assemble(args) -> int:
    """One-off: the readers' files (`<dir>/<pmid>.json`) and the paper metadata into the JSON."""
    meta = json.loads(args.meta.read_text(encoding="utf-8"))
    old = load() if DATA.exists() else {}
    sheet = sheet_rows()
    doc: dict[str, Any] = {
        "schema": SCHEMA,
        "what": "Group sizes of the ITP rows of DrugAge as the papers state them, read twice. Data only: nothing "
                "in the ranking uses it.",
        "read_on": meta["read_on"],
        "model": meta["model"],
        "scopes": {"pooled": "the three sites together", "TJL": "The Jackson Laboratory",
                   "UM": "University of Michigan", "UT": "University of Texas Health Science Center at San Antonio"},
        "definitions": DEFINITIONS,
        "notes": old.get("notes", meta.get("notes", [])),
        "papers": {},
        "reviews": old.get("reviews", {}),
        "flags": old.get("flags", meta.get("flags", {})),
        "rows": [],
    }
    readings = {}
    for pmid, m in meta["papers"].items():
        readings[pmid] = {r: json.loads((getattr(args, r) / f"{pmid}.json").read_text(encoding="utf-8"))
                          for r in READERS}
        paper = dict(m)
        paper["read"] = {r: {"reader": m["readers"][r],
                             "read_in_full": readings[pmid][r].get("read_in_full"),
                             "not_in_text": readings[pmid][r].get("not_in_text", ""),
                             "general": readings[pmid][r].get("general", [])} for r in READERS}
        del paper["readers"]
        paper["note"] = old.get("papers", {}).get(pmid, {}).get("note", m.get("note", ""))
        doc["papers"][pmid] = paper
    for row in sheet:
        pmid = row["pubmed_id"]
        rec = {"row_id": row["row_id"], "pmid": pmid,
               **{k: row[k] for k in ("compound_name", "gender", "age_at_initiation", "dosage", "treatment_duration")},
               "readings": {r: readings[pmid][r]["rows"][row["row_id"]] for r in READERS}, "cells": {}}
        doc["rows"].append(rec)
    DATA.write_text(dump(compared(doc)), encoding="utf-8")
    print(f"{DATA.relative_to(ROOT)}: {len(doc['rows'])} rows, {len(doc['papers'])} papers")
    return 0


# ── checks ──────────────────────────────────────────────────────────────────────────────────────────────────────

def _numbers(text: str) -> list[str]:
    return re.findall(r"\d+", text.replace(",", ""))


def problems(doc: dict, texts: Optional[Path] = None) -> list[str]:
    """Generic checks. None knows how a paper phrases a size."""
    errs: list[str] = []
    if doc.get("schema") != SCHEMA:
        errs.append(f"schema is not {SCHEMA}")
    sheet = {r["row_id"]: r for r in sheet_rows()}
    got = [r["row_id"] for r in doc["rows"]]
    if got != list(sheet):
        errs.append("the rows are not the ITP rows of the DrugAge export, in its order")
    lines: dict[str, list[str]] = {}
    for pmid, paper in doc["papers"].items():
        if texts is not None and (texts / f"{pmid}.txt").exists():
            text = (texts / f"{pmid}.txt").read_text(encoding="utf-8")
            if text_sha(text) != paper["source"]["text_sha"]:
                errs.append(f"{pmid}: the text in {texts} is not the text that was read (hash differs)")
            lines[pmid] = [_norm(x) for x in text.splitlines()]

    def quoted(pmid: str, quote: Any, what: str, image: bool = False) -> None:
        if not isinstance(quote, str) or not quote.strip():
            errs.append(f"{what}: no quote")
        elif pmid in lines and not image and not any(_norm(quote) in ln for ln in lines[pmid]):
            errs.append(f"{what}: the quote is not a passage of one line of the paper's text")

    def cell(pmid: str, c: dict, what: str) -> None:
        image = c.get("source") == "image"
        if not isinstance(c.get("n"), int) or isinstance(c.get("n"), bool) or c["n"] <= 0:
            errs.append(f"{what}: n is not a positive whole number")
            return
        if c.get("definition") not in DEFINITIONS:
            errs.append(f"{what}: unknown definition {c.get('definition')!r}")
        if not c.get("where"):
            errs.append(f"{what}: no place in the paper")
        quoted(pmid, c.get("quote"), what, image)
        if isinstance(c.get("quote"), str) and str(c["n"]) not in _numbers(c["quote"]):
            errs.append(f"{what}: {c['n']} is not written in its quote")
        if c.get("definition_quote"):
            quoted(pmid, c["definition_quote"], what + " (definition)", image)
        if image and not any(s.get("kind") == "table_image" for s in doc["papers"][pmid].get("extra_sources", [])):
            errs.append(f"{what}: read from an image the paper's record does not list")

    for row in doc["rows"]:
        rid, pmid = row["row_id"], row["pmid"]
        if rid in sheet and sheet[rid]["pubmed_id"] != pmid:
            errs.append(f"{rid}: wrong paper")
        if pmid not in doc["papers"]:
            errs.append(f"{rid}: paper {pmid} has no record")
            continue
        for reader in READERS:
            reading = row["readings"].get(reader)
            if not isinstance(reading, dict):
                errs.append(f"{rid}: no {reader} reading")
                continue
            for g in GROUPS:
                for s, c in reading.get(g, {}).items():
                    if s not in SCOPES:
                        errs.append(f"{rid}.{reader}.{g}: unknown scope {s}")
                    else:
                        cell(pmid, c, f"{rid}.{reader}.{g}.{s}")
            for i, c in enumerate(reading.get("other_counts", [])):
                cell(pmid, c, f"{rid}.{reader}.other_counts[{i}]")
            if not any(reading.get(g) for g in GROUPS) and not reading.get("remarks"):
                errs.append(f"{rid}.{reader}: an empty reading must say why")
        want = compare_row(row["readings"]["first"], row["readings"]["second"], doc.get("reviews", {}), rid)
        if row.get("cells") != want:
            errs.append(f"{rid}: the stored comparison is not what the two readings give")
    for pmid, paper in doc["papers"].items():
        for reader in READERS:
            for i, g in enumerate(paper["read"][reader]["general"]):
                quoted(pmid, g.get("quote"), f"{pmid}.{reader}.general[{i}]")
    for rid, flag in doc.get("flags", {}).items():
        if rid not in sheet or not str(flag).strip():
            errs.append(f"flag {rid}: not a row of the sheet, or empty")
    keys = {f"{r['row_id']}.{k}" for r in doc["rows"] for k in r["cells"]}
    for key, review in doc.get("reviews", {}).items():
        if key not in keys:
            errs.append(f"review {key}: no such cell")
            continue
        rid = key.split(".")[0]
        row = next(r for r in doc["rows"] if r["row_id"] == rid)
        if row["cells"][key.split(".", 1)[1]]["status"] == "agree":
            errs.append(f"review {key}: the readings agree, nothing to settle")
        if not review.get("reason"):
            errs.append(f"review {key}: no reason")
        if review.get("value") is not None:
            if review["value"] not in (row["cells"][key.split(".", 1)[1]]["first"],
                                       row["cells"][key.split(".", 1)[1]]["second"]):
                errs.append(f"review {key}: settles on a value neither reader recorded")
    return errs


def cmd_check(args) -> int:
    doc = load()
    errs = problems(doc, args.texts)
    for e in errs:
        print(e)
    if args.texts is not None:
        have = [p for p in doc["papers"] if (args.texts / f"{p}.txt").exists()]
        print(f"quotes checked against the text of {len(have)} of {len(doc['papers'])} papers")
    print("OK" if not errs else f"{len(errs)} problem(s)")
    return 1 if errs else 0


# ── the page ────────────────────────────────────────────────────────────────────────────────────────────────────

def stats(doc: dict) -> dict:
    rows = doc["rows"]
    cells = [(r, k, c) for r in rows for k, c in r["cells"].items()]
    st: dict[str, Any] = {"rows": len(rows), "papers": len(doc["papers"])}
    st["cells"] = len(cells)
    st["by_status"] = Counter(c["status"] for _, _, c in cells)
    st["reviewed"] = sum(1 for _, _, c in cells if c["status"] != "agree" and c.get("review"))
    st["settled"] = sum(1 for _, _, c in cells if c["status"] != "agree" and final(c) is not None)
    st["usable_cells"] = sum(1 for _, _, c in cells if final(c) is not None)
    st["image_cells"] = sum(1 for _, _, c in cells if c.get("source") == "image")

    def has(row, key, agreed_only=False):
        c = row["cells"].get(key)
        if c is None:
            return False
        return c["status"] == "agree" if agreed_only else final(c) is not None

    st["rows_any_read"] = sum(1 for r in rows if r["cells"])
    st["rows_any"] = sum(1 for r in rows if any(final(c) is not None for c in r["cells"].values()))
    st["rows_treated"] = sum(1 for r in rows if has(r, "treated.pooled"))
    st["rows_control"] = sum(1 for r in rows if has(r, "control.pooled"))
    st["rows_both"] = sum(1 for r in rows if has(r, "treated.pooled") and has(r, "control.pooled"))
    st["rows_both_agreed"] = sum(1 for r in rows if has(r, "treated.pooled", True) and has(r, "control.pooled", True))
    st["rows_sites"] = sum(1 for r in rows if all(has(r, f"{g}.{s}") for g in GROUPS for s in SITES))
    st["rows_some_site"] = sum(1 for r in rows if any(has(r, f"{g}.{s}") for g in GROUPS for s in SITES))
    st["rows_none"] = st["rows"] - st["rows_any"]
    st["rows_all_agree"] = sum(1 for r in rows if r["cells"] and all(c["status"] == "agree" for c in r["cells"].values()))
    st["rows_with_difference"] = sum(1 for r in rows if any(c["status"] != "agree" for c in r["cells"].values()))
    agreed = [c for _, _, c in cells if c["status"] == "agree"]
    st["definition_same"] = sum(1 for c in agreed if c["definitions"][0] == c["definitions"][1])
    st["agreed"] = len(agreed)
    st["definition_use"] = Counter(c["definitions"][0] or c["definitions"][1] for _, _, c in cells if final(c) is not None)
    # where a group has its pooled size and all three sites: do the sites add up to it?
    sums = Counter()
    for r in rows:
        for g in GROUPS:
            vals = [final(r["cells"].get(f"{g}.{s}")) for s in SCOPES]
            if all(v is not None for v in vals):
                sums["equal" if vals[0] == sum(vals[1:]) else "unequal"] += 1
    st["site_sums"] = sums
    return st


def paper_stats(doc: dict, pmid: str) -> dict:
    rows = [r for r in doc["rows"] if r["pmid"] == pmid]
    cells = [c for r in rows for c in r["cells"].values()]
    return {
        "rows": len(rows),
        "treated": sum(1 for r in rows if final(r["cells"].get("treated.pooled")) is not None),
        "control": sum(1 for r in rows if final(r["cells"].get("control.pooled")) is not None),
        "sites": sum(1 for r in rows if any(final(r["cells"].get(f"{g}.{s}")) is not None for g in GROUPS for s in SITES)),
        "cells": len(cells),
        "agree": sum(1 for c in cells if c["status"] == "agree"),
        "differ": sum(1 for c in cells if c["status"] == "differ"),
        "one": sum(1 for c in cells if c["status"] in ("first_only", "second_only")),
    }


def _md(text: Any) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def _table(head: list[str], rows: list[list[Any]], right: tuple[int, ...] = ()) -> list[str]:
    out = ["| " + " | ".join(head) + " |",
           "|" + "|".join("---:" if i in right else "---" for i in range(len(head))) + "|"]
    out += ["| " + " | ".join(_md(c) for c in r) + " |" for r in rows]
    return out


def _pct(a: int, b: int) -> str:
    return f"{a} of {b}" + (f" ({round(100 * a / b)}%)" if b else "")


def _cite(doc: dict, pmid: str) -> str:
    p = doc["papers"][pmid]
    return f"{p['first_author']} {p['year']}"


def _show(cell: Optional[dict]) -> str:
    """A size for the row table: the agreed value, a settled value marked †, a difference left open marked ‡."""
    if cell is None:
        return ""
    if cell["status"] == "agree":
        return str(cell["value"])
    value = final(cell)
    return f"{value}†" if value is not None else "‡"


def render(doc: dict) -> str:
    st = stats(doc)
    papers = doc["papers"]
    L: list[str] = []
    w = L.append
    w("# ITP cohort sizes: what the 15 papers state")
    w("")
    w("**Status: data for review.** This is item B3-ITP of the action points. Nothing here changes a truth value, a "
      "`.metta` file or the ranker, and the DrugAge pooling of item B3 does not read these sizes. Whether a group "
      "size becomes a weight, and which count is the observation, are decisions 2 to 4.")
    w("")
    w("This page is generated by `python scripts/atlas/itp_cohorts.py render` from `data/atlas/itp_cohorts.json`. "
      "Edit the JSON or the script, not this page.")
    w("")
    w("## In short")
    w("")
    bs = st["by_status"]
    one = bs["first_only"] + bs["second_only"]
    w(f"- DrugAge marks **{st['rows']} rows from {st['papers']} publications** as ITP. A row is one compound at one "
      "dose and starting age in one sex.")
    w(f"- **{_pct(st['rows_any'], st['rows'])} rows have at least one size.** {st['rows_both']} have both the "
      f"treated and the control group's size for the three sites together, {st['rows_treated']} the treated "
      f"group's, {st['rows_control']} the control group's. {st['rows_sites']} rows have both groups' sizes at each "
      f"of the three sites; {st['rows_some_site']} have some size per site.")
    w(f"- **{st['rows_none']} rows have no size**: the paper does not state one in the text that could be read.")
    if bs["agree"] == st["cells"]:
        w(f"- **The two readings agree everywhere.** Either reader filled {st['cells']} cells (a cell is one group "
          f"of one row in one scope: the three sites together, or one site). Both recorded the same number in "
          f"**all {st['cells']}**, and no cell was filled by one reader alone. The {st['rows_none']} empty rows are "
          "empty in both readings.")
    else:
        w(f"- **The two readings.** Either reader filled {st['cells']} cells (a cell is one group of one row in one "
          f"scope: the three sites together, or one site). They recorded the same number in "
          f"**{_pct(bs['agree'], st['cells'])}**, different numbers in {bs['differ']}, and one reader alone filled "
          f"{one}. {st['rows_all_agree']} rows agree in every cell; {st['rows_with_difference']} rows have at least "
          "one cell that differs or that one reader alone filled.")
        w(f"- Of the {st['cells'] - bs['agree']} cells without agreement, a third look at the paper settled "
          f"{st['settled']} on one of the two readings and left {st['cells'] - bs['agree'] - st['settled']} empty. "
          "They are listed below with the reason.")
        w(f"- So **{st['usable_cells']} cells carry a size**: {bs['agree']} agreed by both readings and "
          f"{st['settled']} settled by the third look.")
    if doc.get("flags"):
        w(f"- **Agreed is not the same as usable.** {len(doc['flags'])} rows carry a caution: in "
          f"{sum(1 for t in doc['flags'].values() if 'not a matched pair' in t)} of them the treated and the "
          "control count are not for the same sites.")
    full = [p for p in papers if papers[p]["coverage"] == "full"]
    w(f"- **Papers.** {len(full)} of {st['papers']} papers state a size for their rows in the text that was read. "
      f"The other {st['papers'] - len(full)} are listed under \"Papers whose sizes could not be read in full\".")
    if st["agreed"]:
        w(f"- **What the count is.** The readers gave the same meaning to the count in "
          f"{_pct(st['definition_same'], st['agreed'])} agreed cells. Most counts stand in a survival table "
          "without a word on whether removed mice are in them; see \"What a count means\".")
    ss = st["site_sums"]
    if ss:
        w(f"- **Sites add up.** Where a group has its pooled size and all three site sizes, the sites sum to the "
          f"pooled size in {_pct(ss['equal'], ss['equal'] + ss['unequal'])} groups. No size on this page is a sum: "
          "this is a check, not a source.")
    w("")
    w("## What was read, and how")
    w("")
    kinds = Counter(p["source"]["kind"] for p in papers.values())
    w(f"The text of {kinds['pmc_xml']} papers is the full-text XML PubMed Central gives out (NCBI E-utilities "
      f"efetch, db=pmc); {kinds['pmc_page']} papers, whose publishers do not allow the XML, were read from their "
      "public PubMed Central page. The request carries the paper's id and nothing else. The text is not stored "
      "in the repository: a record keeps the passages it quotes and a hash of the text it was read from. "
      "Supplement files were not read.")
    images = [(pmid, s) for pmid, p in papers.items() for s in p.get("extra_sources", []) if s["kind"] == "table_image"]
    for pmid, s in images:
        w("")
        w(f"One table is an image, not text: {s['what']} of PMID {pmid}. It was read as an image, twice "
          f"({st['image_cells']} cells). A quote from it is the row as read and cannot be checked against text.")
    w("")
    w(f"Read by {doc['model']} on {doc['read_on']}. Each paper has two readings by readers that did not see each "
      "other's work; who read what is in the per-paper table. The readers followed the same written rules:")
    w("")
    w("1. Only the paper's text counts: nothing from memory of the paper, of the programme or of another cohort.")
    w("2. A cell the paper does not state stays empty. Nothing is calculated: no sum of sites, no subtraction, no "
      "\"about 50 per group\", no count carried over from another group, sex, site, dose or cohort.")
    w("3. A design statement (planned or approximate sizes) is not a count of a group. It is kept with the paper "
      "(`general`), not in a row.")
    w("4. Every count comes with the passage it was read from, copied from the text, and the place in the paper. "
      "For a table the passage is the row from its start up to the cell.")
    w("5. A row is one sex: the treated group of that sex at that dose and starting age, and the control group of "
      "the same sex the paper compares it with. Rows that share a control group repeat its counts.")
    w("6. Each count says what it counts: " + "; ".join(f"`{k}` ({v})" for k, v in DEFINITIONS.items()) + ".")
    w("")
    w("`check` verifies what is mechanical: every number is written in its quote, every quote is a passage of one "
      "line of the paper's text (with `--texts`), the comparison stored in the JSON is what the two readings give, "
      "and a third look settles only on a value one of the readers recorded.")
    w("")
    w("## Per paper")
    w("")
    w("Rows with a size for the three sites together (treated, control), rows with any size per site, and how the "
      "two readings compare over the cells either filled.")
    w("")
    rows_tbl = []
    for pmid, p in papers.items():
        ps = paper_stats(doc, pmid)
        rows_tbl.append([f"[{pmid}](https://doi.org/{p['doi']})", f"{_cite(doc, pmid)}, {p['journal']}", ps["rows"],
                         ps["treated"], ps["control"], ps["sites"], ps["cells"], ps["agree"], ps["differ"], ps["one"],
                         p["read"]["first"]["reader"], p["read"]["second"]["reader"]])
    L += _table(["PMID", "Paper", "Rows", "Treated", "Control", "Per site", "Cells", "Same", "Differ", "One reader",
                 "First reading", "Second reading"], rows_tbl, right=(2, 3, 4, 5, 6, 7, 8, 9))
    w("")
    w("## Papers whose sizes could not be read in full")
    w("")
    labels = {"no_sizes_in_text": "The text states no group size",
              "partial": "The text states some sizes",
              "table_image": "The sizes are in a table that is an image"}
    for kind, label in labels.items():
        group = [p for p in papers if papers[p]["coverage"] == kind]
        if not group:
            continue
        w(f"**{label}** ({len(group)}):")
        w("")
        for pmid in group:
            p = papers[pmid]
            w(f"- PMID {pmid} ({_cite(doc, pmid)}; {paper_stats(doc, pmid)['rows']} rows). {p['note']}")
        w("")
    per_site = [p for p in full if paper_stats(doc, p)["sites"] == paper_stats(doc, p)["rows"]]
    w(f"The other {len(full)} papers give a count for every row they can be matched to, at least for the sites "
      f"together. {len(per_site)} of them also give the counts per site for every row "
      f"(PMID {', '.join(per_site)}); the others keep the per-site counts in supplementary tables or give only "
      "ranges.")
    w("")
    w("## Where the two readings do not agree")
    w("")
    diff = [(r, k, c) for r in doc["rows"] for k, c in r["cells"].items() if c["status"] != "agree"]
    if not diff:
        w("Nowhere: every cell either reader filled holds the same number in both readings.")
    else:
        w("Every cell where the readers recorded different numbers or only one recorded a number, with what a third "
          "look at the paper found. The third look is the main session's, which had seen both readings.")
        w("")
        tbl = []
        for r, k, c in diff:
            rv = c.get("review") or {}
            tbl.append([r["row_id"].removeprefix("DrugAgeRow_"), r["pmid"], f"{r['compound_name']}, {r['gender'].lower()}",
                        k.replace(".", ", "), c["first"] if c["first"] is not None else "–",
                        c["second"] if c["second"] is not None else "–",
                        rv.get("value") if rv.get("value") is not None else "left empty", rv.get("reason", "not looked at")])
        L += _table(["Row", "PMID", "Compound, sex", "Cell", "First", "Second", "Third look", "Why"], tbl, right=(4, 5))
    flags = doc.get("flags", {})
    if flags:
        w("")
        w("## Agreed, but to be used with care")
        w("")
        w("Agreement says that two readers took the same number from the same place. It does not say the number is "
          f"the right weight. {len(flags)} rows carry a caution, written after a third look at the paper; they are "
          "marked * in the row table.")
        w("")
        by_text: dict[str, list[dict]] = defaultdict(list)
        for r in doc["rows"]:
            if r["row_id"] in flags:
                by_text[flags[r["row_id"]]].append(r)
        for text, rs in by_text.items():
            who = "; ".join(f"{r['row_id'].removeprefix('DrugAgeRow_')} ({r['compound_name']}, {r['gender'].lower()}, "
                            f"from {r['age_at_initiation']})" for r in rs)
            w(f"- PMID {rs[0]['pmid']}, rows {who}. {text}")
    w("")
    w("## What a count means")
    w("")
    w("The papers use the word count, N or number. The readers' label for it, over the cells that carry a size: "
      + ", ".join(f"`{k}` {v}" for k, v in sorted(st["definition_use"].items(), key=lambda x: -x[1])) + ".")
    w("")
    w("What the papers themselves say about their count, in the passages the readers quoted for it (a paper that "
      "is not listed says nothing):")
    w("")
    for pmid in papers:
        quotes: dict[str, None] = {}
        for r in doc["rows"]:
            if r["pmid"] != pmid:
                continue
            for reader in READERS:
                for g in GROUPS:
                    for c in r["readings"][reader].get(g, {}).values():
                        if c.get("definition_quote") and c.get("source") != "image":
                            quotes.setdefault(_norm(c["definition_quote"]))
        if quotes:
            w(f"- PMID {pmid} ({_cite(doc, pmid)}): " + " / ".join(f'"{q}"' for q in quotes))
    common = []
    for sex in ("Male", "Female"):
        sizes = Counter(final(r["cells"].get("treated.pooled")) for r in doc["rows"]
                        if r["gender"] == sex and final(r["cells"].get("treated.pooled")) is not None)
        if sizes:
            n, k = sizes.most_common(1)[0]
            common.append(f"{k} of the {sum(sizes.values())} {sex.lower()} treated groups with a size have exactly {n} mice")
    if common:
        w("")
        w("One sign of what the tables print: " + ", and ".join(common) + ", across cohorts and papers. A count "
          "that repeats like this is more likely the number entered by design than the number left after removals.")
    w("")
    w("A count that excludes removed mice is smaller than the number entered, and the log-rank test of these papers "
      "uses the entered mice with the removed ones censored. Which of the two is the observation count is part of "
      "decision 2.")
    w("")
    w("## Control groups are shared")
    w("")
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for r in doc["rows"]:
        n = final(r["cells"].get("control.pooled"))
        if n is not None:
            groups[(r["pmid"], r["gender"], r["readings"]["first"].get("control_group", ""), n)].append(r)
    w(f"The {st['rows_control']} rows with a control size rest on {len(groups)} control groups: one group of each "
      "sex serves every compound of its cohort. A weight that counts the control mice once per row counts them "
      "several times.")
    w("")
    L += _table(["PMID", "Sex", "Control group (first reader's name)", "Size", "Rows it serves"],
                [[k[0], k[1], k[2], k[3], len(v)] for k, v in groups.items()], right=(3, 4))
    w("")
    same = defaultdict(set)
    for (pmid, sex, _, n) in groups:
        same[(sex, n)].add(pmid)
    shared = {k: v for k, v in same.items() if len(v) > 1}
    if shared:
        w("The same control size appears in more than one paper for: "
          + "; ".join(f"{sex.lower()}s, {n} (PMID {', '.join(sorted(v))})" for (sex, n), v in sorted(shared.items()))
          + ". These may be the same mice reported twice; the papers were not compared to find out.")
        w("")
    w("## The rows")
    w("")
    w("Sizes as treated / control. A number is what both readings recorded; † marks a cell settled by the third "
      "look; ‡ a difference left open; * a row with a caution above; an empty place means the paper's text states "
      "nothing.")
    w("")
    tbl = []
    for r in doc["rows"]:
        c = r["cells"]

        def pair(scope: str) -> str:
            t, k = _show(c.get(f"treated.{scope}")), _show(c.get(f"control.{scope}"))
            return f"{t} / {k}" if (t or k) else ""

        tbl.append([r["row_id"].removeprefix("DrugAgeRow_") + ("*" if r["row_id"] in doc.get("flags", {}) else ""),
                    r["pmid"], r["compound_name"], r["gender"][0],
                    r["age_at_initiation"], r["dosage"], pair("pooled"), pair("TJL"), pair("UM"), pair("UT")])
    L += _table(["Row", "PMID", "Compound", "Sex", "Start", "Dose", "Three sites", "TJL", "UM", "UT"], tbl)
    w("")
    if doc.get("notes"):
        w("## Notes on the sheet and on the reading")
        w("")
        for note in doc["notes"]:
            w(f"- {note}")
        w("")
    w("## Sources")
    w("")
    w("According to PubMed and PubMed Central, from which the papers were read:")
    w("")
    for pmid, p in papers.items():
        w(f"- {p['first_author']} et al. {p['title']} *{p['journal']}* {p['year']}. PMID {pmid}, {p['pmcid']}, "
          f"[doi:{p['doi']}](https://doi.org/{p['doi']})")
    w("")
    return "\n".join(L)


def cmd_render(args) -> int:
    text = render(load())
    if args.check:
        if not DOC.exists() or DOC.read_text(encoding="utf-8") != text:
            print(f"{DOC.relative_to(ROOT)} is not what the JSON renders; run render", file=sys.stderr)
            return 1
        return 0
    DOC.write_text(text, encoding="utf-8")
    print(f"{DOC.relative_to(ROOT)}: {len(text.splitlines())} lines")
    return 0


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd")
    p = sub.add_parser("sheet")
    p.add_argument("--filled", action="store_true")
    p = sub.add_parser("assemble")
    p.add_argument("--first", type=Path, required=True)
    p.add_argument("--second", type=Path, required=True)
    p.add_argument("--meta", type=Path, required=True)
    p = sub.add_parser("compare")
    p.add_argument("--check", action="store_true")
    p = sub.add_parser("fetch")
    p.add_argument("--texts", type=Path, required=True)
    p.add_argument("--refresh", action="store_true")
    p = sub.add_parser("check")
    p.add_argument("--texts", type=Path)
    p = sub.add_parser("render")
    p.add_argument("--check", action="store_true")
    args = parser.parse_args(argv)
    if args.cmd in (None, "sheet"):
        write_sheet(sys.stdout, load() if getattr(args, "filled", False) else None)
        return 0
    return {"assemble": cmd_assemble, "compare": cmd_compare, "fetch": cmd_fetch, "check": cmd_check,
            "render": cmd_render}[args.cmd](args)


if __name__ == "__main__":
    sys.exit(main())
