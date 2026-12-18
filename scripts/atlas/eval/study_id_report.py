"""One paper, two spellings: what the cardiovascular ranking does when a paper is one study however its id was written.

    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.study_id_report                  # rank, write both files
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.study_id_report --reuse          # from the stored responses
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.study_id_report --check          # write nothing; needs no engine
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.study_id_report --check --engine # write nothing; rank again

Run it from the repository root with `PLN_WORKER_POOL_SIZE=0` when the ranker is called.

The question (item G13 of docs/atlas_pln/ACTION_POINTS.md)
----------------------------------------------------------
An Atlas link names a paper `PMID:27841876`; the DrugAge build names it `PMID_27841876`. The ranker keeps two routes that
rest on one study from being revised together as independent evidence, and it did not see one paper in the two
spellings. How many compounds does that touch, and what happens to their score and rank when it is corrected?

What it does
------------
Each of the 35 cardiovascular cases of `cases.build_cases` (the cases of the trace comparison, G2) is ranked twice: as
today, and with the request's `one_paper_one_unit`. The responses are stored under
docs/atlas_pln/eval/runs/<label>/responses/{off,on}/ (git-ignored). Both are then valued under each rule set a request
may name, by `core.atlas_tv`, exactly as the trace comparison does. For every case it records

* the papers named in both spellings and the links each joined (the engine's own list, `engine.one_paper_one_unit`);
* every item whose counted routes share such a paper: its score and rank before and after under each rule set, and
  which of its routes entered the revision before and after;
* every other item whose score or rank moved.

The knowledge base is also read as text, without the engine: every paper a DrugAge row and an Atlas fact both name (all
risk areas, not only this one), the claims stored more than once, the papers two Atlas links cite without an
`EvidenceId`, and where the symbol `Colchine` is read.

Outputs: docs/atlas_pln/eval/STUDY_ID_REPORT.md and docs/atlas_pln/eval/study_id_report.json, both generated. The JSON
holds the records and `summary`, which is computed from the records alone (`summarise`); the page is rendered from the
JSON alone (`render`). So `--check` proves without an engine that the summary is what the records give and the page is
what the JSON renders, and `--check --engine` ranks again and proves the records are what the ranker gives today.

Nothing here reads a clock or a random number.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "scripts.atlas.eval"

from .cases import build_cases, load_pc_rows  # noqa: E402
from .common import EVAL_DOCS, REPO, RUNS_DIR  # noqa: E402
from . import trace_comparison as tc  # noqa: E402

for _p in (str(REPO / "pln_chat"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core import atlas_tv  # noqa: E402
from core import study_ids as si  # noqa: E402

REPORT = EVAL_DOCS / "STUDY_ID_REPORT.md"
RESULTS = EVAL_DOCS / "study_id_report.json"
G2_RESULTS = EVAL_DOCS / "trace_comparison.json"
GENERATED_BY = "scripts/atlas/eval/study_id_report.py"
LABEL = "study_id_report"
FLAG = "one_paper_one_unit"
ARMS = ("off", "on")
DEMO_CASE = tc.DEMO_CASE
RULE_SETS = tc.RULE_SETS
RULE_SET_IDS = tc.RULE_SET_IDS
#: two scores closer than this are the same number (the file keeps ten decimals)
SAME = 1e-9
DRUGAGE_BUILD = REPO / "build" / "drugage_etl.metta"
SYMBOL = "Colchine"

#: the columns of a row of `moved` and of a sharing item's `rule_sets`
COLUMNS = ["rank before", "score before", "rank after", "score after", "rank in its section before",
           "rank in its section after"]
R_RANK_OFF, R_SCORE_OFF, R_RANK_ON, R_SCORE_ON, R_SECTION_OFF, R_SECTION_ON = range(6)


class ReportError(RuntimeError):
    """The run cannot say what the report would claim."""


_r = tc._r
dumps = tc.dumps


# ── where a study id is compared: the inventory ─────────────────────────────────

#: Every place found that compares a study id, uses one as a key, or reads one out of a text. `needs` is a string the
#: file must still hold (checked on every run, so a line of the table cannot outlive the code it names). `served`:
#: "yes" = it now reads ids with core/study_ids.py; "no" = left as it was, with the reason.
INVENTORY: tuple[dict, ...] = (
    {"file": "pln_chat/core/atlas_ranker.py", "needs": "def _evidence_units(", "where": "`AtlasStep._evidence_units`",
     "does": "Groups the links that rest on one study into one evidence unit. The key is the `EvidenceId` string as "
             "written; when several links join a pair, the one whose reference cites the id is taken.",
     "served": "yes",
     "note": "The citation test is `study_ids.cites` (was: the id as a substring of the reference). With the switch, the "
             "papers of a pooled DrugAge link are read with `study_ids.pubmed_id` and joined. This is the comparison "
             "that had the gap."},
    {"file": "pln_chat/core/atlas_ranker.py", "needs": "def _human_nulls(", "where": "`AtlasStep._human_nulls`",
     "does": "Finds the links that rest on the study of a human null: an `EvidenceId` equal to the null's id, or a "
             "reference citing it.",
     "served": "yes",
     "note": "`study_ids.study_id` and, for a null on a PubMed paper, `study_ids.cites` (was: a local function and a "
             "regular expression). With the switch a null also shares a unit with a DrugAge link that pools its paper; "
             "no such null exists today."},
    {"file": "pln_chat/core/atlas_ranker.py", "needs": "def _attach_support(", "where": "`_attach_support`",
     "does": "Gives a claim stored twice one link per distinct citation. The key is the whole reference text.",
     "served": "no",
     "note": "A reference is free text that may cite several papers, not an id. Two citations that differ only in "
             "spelling would count twice; none does today."},
    {"file": "pln_chat/core/atlas_tv.py", "needs": "study_id(entry.get(\"pmid\"))", "where": "`TwoSidedTable.get`",
     "does": "Attaches a two-arm trial to a route link only when the trial's paper is one the link names.",
     "served": "yes",
     "note": "`study_ids.study_id` on both sides (was: `removeprefix(\"PMID:\")`, which left `PMID_<number>` unread)."},
    {"file": "pln_chat/core/atlas_tv.py", "needs": "def _merge(", "where": "`_merge`, `_with_nulls`",
     "does": "The Python port of the read-out for a `tv_policy` block: routes with disjoint units are merged.",
     "served": "n/a",
     "note": "Compares the integer units the ranker recorded, never an id, so it follows the switch without a change."},
    {"file": "pln_chat/core/atlas_explain.py", "needs": "_PMID_RE = re.compile(", "where": "`parse_reference`",
     "does": "Reads `PMID:<number>` out of a reference to print it in an explanation.",
     "served": "no",
     "note": "Display only, no comparison. Reading more spellings would change explanation text with the switch off."},
    {"file": "pln_chat/core/pln_chainer.py", "needs": "(ReportedIn $r $p)", "where": "`collect_links` (`_PAPER_Q`)",
     "does": "Reads each DrugAge row's paper from the engine and keeps it on the pooled link as written (`papers`).",
     "served": "n/a",
     "note": "Carries the id, compares nothing. This is where `PMID_<number>` enters a response."},
    {"file": "pln_chat/ontology/drugage_fold.py", "needs": "def _unit_key(", "where": "`evidence_unit_of`, `_unit_key`",
     "does": "Pools DrugAge rows per paper before the revision across papers. The key is the `PMID_<number>` token.",
     "served": "no",
     "note": "One source and one spelling, so nothing is missed. It is also where a shared paper would have to be taken "
             "out of the pool if only that paper, not the whole pooled link, were to be left out."},
    {"file": "pln_chat/ontology/gene_index.py", "needs": "def normalise_pmid(", "where": "`normalise_pmid`",
     "does": "Reads `PMID_PMID_<number>`, `PMID_<number>` and a bare number as `PMID_<number>` for the CellAge rows.",
     "served": "no",
     "note": "A second normaliser, for the gene queries, outside the Atlas ranker. It agrees with `study_ids` on every "
             "numeric id; switching it means running the gene-query tests, which this change does not touch."},
    {"file": "pln_chat/ontology/expansion_schema.py", "needs": "_PMID_RE = re.compile(", "where": "`_PMID_RE`",
     "does": "Finds a PubMed id in a proposed knowledge-base entry, in any of three spellings.",
     "served": "no", "note": "Reads an id out of model-written text for the ontology expansion; not the ranker."},
    {"file": "scripts/atlas/eval/backtest.py", "needs": "from core.atlas_ranker import HUMAN_TRIAL_CATEGORIES, study_id",
     "where": "`Kb.study_ids`, `kb_twin`, the held-out studies",
     "does": "Hides the links of a held-out study, by the ranker's own `study_id`.",
     "served": "yes",
     "note": "It imports the ranker's function, which is now the shared one. Its own "
             "`replace(\"PMID_\", \"PMID:\")` before the call is now redundant and was left in place."},
    {"file": "scripts/atlas/build_risk_layers.py", "needs": "removeprefix(\"PMID:\")", "where": "the biomarker-layer build",
     "does": "Matches a null outcome study to a biomarker link while writing the layer files.",
     "served": "no", "note": "A build step whose output is committed `.metta` text; not touched so that no file is regenerated."},
    {"file": "scripts/atlas/study_records.py", "needs": "_PMID_TOKEN = re.compile(", "where": "`_PMID_TOKEN`",
     "does": "Lists the papers the Atlas references cite, to build one study record per paper.",
     "served": "no", "note": "Reads the Atlas spelling only, which is the only one in those files."},
    {"file": "scripts/atlas/eval/kb.py", "needs": "pmid.startswith(\"PMID_\")", "where": "the DrugAge rows of the baseline",
     "does": "Drops `PMID_` so the build's rows read like the release CSV.", "served": "no",
     "note": "A format conversion for the baseline arm; no comparison with an Atlas id."},
    {"file": "scripts/atlas/examples/render.py", "needs": "def pmid_of(", "where": "`pmid_of`",
     "does": "Takes the number out of `PMID:<number>` to look up a study record for a worked-example page.",
     "served": "no", "note": "Generated pages are checked byte for byte; not touched."},
)

#: where an id is written, for the page
WRITERS = (
    ("the DrugAge build, `drugage_etl.py`", "`(ReportedIn <row> PMID_<number>)`", "a symbol"),
    ("the Atlas builders (`scripts/atlas/build_*.py`, `pln_chat/core/atlas_evidence.py`)",
     "`(EvidenceId <from> <to> \"PMID:<number>\")`, and `PMID:<number>` inside an `EffectSource` reference", "a string"),
    ("the Atlas builders", "`(HumanNull <compound> <disease> \"<number>\" <tier>)`", "a string, the bare number"),
)


def check_inventory(repo: Path = REPO) -> list[str]:
    """The inventory lines whose file no longer holds what the line names."""
    out = []
    for row in INVENTORY:
        path = repo / row["file"]
        if not path.is_file() or row["needs"] not in path.read_text(encoding="utf-8"):
            out.append(f"{row['file']}: `{row['needs']}` is not there")
    return out


# ── the knowledge base as text ──────────────────────────────────────────────────

_EVIDENCE_ID = re.compile(r'^\(EvidenceId (\S+) (\S+) "([^"]*)"\)')
_HUMAN_NULL = re.compile(r'^\(HumanNull (\S+) (\S+) "([^"]*)" (\S+)\)')
_EFFECT = re.compile(r"^\(Effect (\S+) (\S+) (\S+) \(stv (\S+) (\S+)\)\)")
_EFFECT_SOURCE = re.compile(r'^\(EffectSource (\S+) (\S+) (\S+) "([^"]*)" (\S+)\)')
_USES = re.compile(r"^\(UsesIntervention (\S+) (\S+)\)")
_REPORTED = re.compile(r"^\(ReportedIn (\S+) (\S+)\)")
_SPECIES = re.compile(r"^\(UsesSpecies (\S+) (\S+)\)")


def atlas_files(repo: Path = REPO) -> list[Path]:
    """The Atlas data files of the stack the ranker loads, in name order."""
    from core import pln_runner
    return sorted((Path(p) for p in pln_runner.atlas_stack(None) if Path(p).name.startswith("atlas_")),
                  key=lambda p: p.name)


def read_knowledge_base(repo: Path = REPO, drugage: Path = DRUGAGE_BUILD) -> dict:
    """What the files say about study ids, read as text (no engine)."""
    files = atlas_files(repo)
    evidence: list[dict] = []
    nulls: list[dict] = []
    claims: dict[tuple, list[dict]] = {}
    cited: dict[str, list[dict]] = {}
    last_effect: Optional[tuple] = None
    for path in files:
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            where = f"{path.name}:{n}"
            if (m := _EFFECT.match(line)):
                last_effect = m.groups()
            elif (m := _EFFECT_SOURCE.match(line)):
                a, b, kind, ref, tier = m.groups()
                if last_effect is not None and last_effect[:2] == (a, b):
                    claims.setdefault(last_effect, []).append({"at": where, "reference": ref, "tier": tier})
                for number, written in si.cited_pubmed(ref):
                    cited.setdefault(number, []).append({"from": a, "to": b, "at": where, "written": written,
                                                         "fact": "EffectSource", "source_kind": kind, "tier": tier})
                last_effect = None
            elif (m := _EVIDENCE_ID.match(line)):
                evidence.append({"from": m.group(1), "to": m.group(2), "id": m.group(3), "at": where})
            elif (m := _HUMAN_NULL.match(line)):
                nulls.append({"from": m.group(1), "to": m.group(2), "id": m.group(3), "at": where})
    row_compound: dict[str, str] = {}
    row_species: dict[str, str] = {}
    papers: dict[str, dict] = {}
    rows_without = 0
    other_tokens = 0
    if not drugage.is_file():
        raise ReportError(f"{drugage} is not there; build it with `bash scripts/run_etl.sh`")
    for line in drugage.read_text(encoding="utf-8").splitlines():
        if (m := _USES.match(line)):
            row_compound[m.group(1)] = m.group(2)
        elif (m := _SPECIES.match(line)):
            row_species[m.group(1)] = m.group(2)
        elif (m := _REPORTED.match(line)):
            number = si.pubmed_id(m.group(2))
            if number is None:
                other_tokens += 1
                continue
            entry = papers.setdefault(number, {"written": set(), "rows": 0, "compounds": set(), "species": set()})
            entry["written"].add(m.group(2))
            entry["rows"] += 1
            if m.group(1) in row_compound:
                entry["compounds"].add(row_compound[m.group(1)])
            if m.group(1) in row_species:
                entry["species"].add(row_species[m.group(1)])
    rows_without = len(row_compound) - sum(p["rows"] for p in papers.values()) - other_tokens

    # every paper a DrugAge row and an Atlas fact both name
    atlas_named: dict[str, list[dict]] = {}
    for number, hits in cited.items():
        atlas_named.setdefault(number, []).extend(hits)
    for e in evidence:
        if (number := si.pubmed_id(e["id"])) is not None:
            atlas_named.setdefault(number, []).append({**{k: e[k] for k in ("from", "to", "at")}, "written": e["id"],
                                                       "fact": "EvidenceId"})
    for e in nulls:
        if (number := si.pubmed_id(e["id"])) is not None:
            atlas_named.setdefault(number, []).append({**{k: e[k] for k in ("from", "to", "at")}, "written": e["id"],
                                                       "fact": "HumanNull"})
    both = []
    for number in sorted(set(atlas_named) & set(papers), key=int):
        both.append({"paper": si.study_key(number), "drugage_written": sorted(papers[number]["written"]),
                     "drugage_rows": papers[number]["rows"], "drugage_compounds": sorted(papers[number]["compounds"]),
                     "drugage_species": sorted(papers[number]["species"]),
                     "atlas": sorted(atlas_named[number], key=lambda h: (h["at"], h["fact"]))})

    # a claim stored more than once
    twice = [{"claim": f"(Effect {a} {b} {sign} (stv {s} {c}))", "from": a, "to": b, "stored": len(rows),
              "citations": [r["reference"] for r in rows], "at": [r["at"] for r in rows]}
             for (a, b, sign, s, c), rows in sorted(claims.items()) if len(rows) > 1]

    # a paper two Atlas links cite, with no EvidenceId that says so
    named = {(e["from"], e["to"], si.pubmed_id(e["id"])) for e in evidence}
    unlinked = []
    for number, hits in sorted(cited.items(), key=lambda kv: int(kv[0])):
        links = sorted({(h["from"], h["to"]) for h in hits})
        if len(links) < 2:
            continue
        lacking = [link for link in links if (*link, number) not in named]
        if lacking:
            unlinked.append({"paper": si.study_key(number), "links": [f"{a} -> {b}" for a, b in links],
                             "without_evidence_id": [f"{a} -> {b}" for a, b in lacking],
                             "one_start": len({a for a, _ in links}) < len(links)})
    spellings = {"evidence_id_pubmed": sum(1 for e in evidence if si.pubmed_id(e["id"]) is not None),
                 "evidence_id_pubmed_not_canonical": sum(1 for e in evidence if si.pubmed_id(e["id"]) is not None
                                                         and e["id"] != si.study_key(e["id"])),
                 "evidence_id_other": sum(1 for e in evidence if si.pubmed_id(e["id"]) is None),
                 "human_null": len(nulls),
                 "human_null_bare_number": sum(1 for e in nulls if e["id"].isdigit()),
                 "papers_cited_in_references": len(cited),
                 "citations_not_canonical": sum(1 for hits in cited.values() for h in hits
                                                if h["written"] != si.study_key(h["written"]))}
    return {"atlas_files": [p.name for p in files], "drugage_file": str(drugage.relative_to(repo)),
            "drugage_rows": len(row_compound), "drugage_papers": len(papers),
            "drugage_rows_without_a_pubmed_id": rows_without + other_tokens,
            "drugage_spelled_other_than_PMID_": sum(1 for p in papers.values() for w in p["written"]
                                                    if w != "PMID_" + si.study_id(w)),
            "spellings": spellings, "named_both_ways": both, "claims_stored_twice": twice,
            "cited_by_two_links_without_evidence_id": unlinked, "symbol": symbol_use(repo)}


def symbol_use(repo: Path = REPO, symbol: str = SYMBOL) -> dict:
    """Where the tracked files hold `symbol` as a whole word, by kind of file."""
    try:
        listed = subprocess.run(["git", "-C", str(repo), "ls-files"], capture_output=True, text=True, check=True).stdout.split("\n")
    except (OSError, subprocess.CalledProcessError) as exc:
        raise ReportError(f"git ls-files failed: {exc}") from None
    word = re.compile(rf"(?<![A-Za-z0-9_]){re.escape(symbol)}(?![A-Za-z0-9_])")
    kinds: dict[str, list[str]] = {}
    mentions = 0
    own = {str(p.relative_to(repo)) for p in (REPORT, RESULTS)} | {GENERATED_BY, "tests/test_atlas_study_ids.py"}
    for name in sorted(n for n in listed if n and n not in own):
        path = repo / name
        if path.suffix not in (".metta", ".py", ".json", ".md") or not path.is_file():
            continue
        found = len(word.findall(path.read_text(encoding="utf-8", errors="replace")))
        if not found:
            continue
        mentions += found
        kind = ("knowledge base (.metta)" if path.suffix == ".metta" and not name.startswith("tests/") else
                "tests and their fixtures" if name.startswith("tests/") else
                "data tables (data/atlas)" if name.startswith("data/") else
                "service code and its reference (pln_chat)" if name.startswith("pln_chat/") else
                "build and report scripts" if name.startswith("scripts/") else
                "recorded pages and reports (docs)")
        kinds.setdefault(kind, []).append(name)
    return {"symbol": symbol, "mentions": mentions, "files": sum(len(v) for v in kinds.values()),
            "by_kind": {k: kinds[k] for k in sorted(kinds)}}


# ── the records: one case ───────────────────────────────────────────────────────

def _is_drugage(link: dict) -> bool:
    return link.get("kind") == "drugage" or link.get("source") == "DrugAge"


def _values(response: dict) -> dict[str, dict]:
    """{rule set: {"items": {name: block}, "order": [...]}} of one response, valued as the trace comparison values it."""
    parity = atlas_tv.legacy_parity(response)
    worst = max(parity["max_abs_difference"].values())
    if parity["errors"] or not parity["same_order"] or worst > tc.PARITY_TOL:
        raise ReportError(f"the Python read-out with the legacy policy is not the engine's (difference {worst:.3g})")
    out = {}
    for pid, policy in tc.policies(response, parity["hop_discount"]).items():
        valued = atlas_tv.revalue_response(response, policy)
        if valued["errors"]:
            raise ReportError(f"{pid}: {valued['errors'][0]}")
        out[pid] = valued
    return out


def _route_rows(block: dict, first_link: dict[tuple, str]) -> list[list]:
    """[path, kind, links, strength, confidence, in the revision, where its first link comes from] of an item's counted
    routes under one rule set, best first."""
    rows = [[" > ".join(r["nodes"]), r["kind"], int(r["hops"]), _r(r["strength"]), _r(r["confidence"]), bool(r["combined"]),
             first_link[tuple(r["stamp"])]] for r in tc._scored_routes(block)]
    return sorted(rows, key=lambda row: (-row[3] * row[4], row[0], not row[5], row[6]))


def case_record(off: dict, on: dict) -> dict:
    """One case ranked without and with the switch: the papers joined, the items that share one, the items that moved."""
    for response in (off, on):
        if not (response.get("engine") or {}).get("complete"):
            raise ReportError("a derivation did not complete")
        if response.get("blocked"):
            raise ReportError("a case with a patient: the comparison is of rankings without one")
    if FLAG in off["engine"] or FLAG not in on["engine"]:
        raise ReportError("the two responses are not one without and one with the switch")
    if off["engine"].get("kb_version") != on["engine"].get("kb_version"):
        raise ReportError("the two rankings read different knowledge bases")
    names = [it["name"] for it in off["items"]]
    if sorted(names) != sorted(it["name"] for it in on["items"]):
        raise ReportError("the switch changed which items are ranked")
    if [e["name"] for e in off.get("not_scored") or ()] != [e["name"] for e in on.get("not_scored") or ()]:
        raise ReportError("the switch changed which candidates are not scored")
    papers = on["engine"][FLAG]["papers"]
    keys = {p["paper"] for p in papers}
    values = {"off": _values(off), "on": _values(on)}
    by_name = {arm: {it["name"]: it for it in response["items"]} for arm, response in (("off", off), ("on", on))}

    def row(name: str, pid: str) -> list:
        a, b = values["off"][pid]["items"][name], values["on"][pid]["items"][name]
        return [a["rank"], _r(a["score"]), b["rank"], _r(b["score"]), a["section_rank"], b["section_rank"]]

    sharing = []
    for name in sorted(names):
        item = by_name["on"][name]
        if ({tuple(r["stamp"]) for r in tc._scored_routes(item)}
                != {tuple(r["stamp"]) for r in tc._scored_routes(by_name["off"][name])}):
            raise ReportError(f"{name}: the switch changed which routes are counted")
        shared = {}
        for key in sorted(keys):
            through = {"drugage": [], "other": []}
            for route in tc._scored_routes(item):
                for link in route["evidence"]:
                    if key in (link.get("study") or ()):
                        through["drugage" if _is_drugage(link) else "other"].append(" > ".join(route["nodes"]))
            if through["drugage"] and through["other"]:
                shared[key] = {k: sorted(set(v)) for k, v in through.items()}
        if not shared:
            continue
        pooled = sorted({p for r in (item.get("animal_lifespan") or {}).get("routes") or () for link in r["evidence"]
                         for p in link.get("papers") or ()})
        first_link = {tuple(r["stamp"]): tc._link_words(r["evidence"][0]) for r in tc._scored_routes(item)}
        sharing.append({"name": name, "display_name": item.get("display_name") or name, "section": item.get("section"),
                        "papers": shared, "papers_pooled": pooled,
                        "rule_sets": {pid: row(name, pid) for pid in RULE_SET_IDS},
                        "routes": {arm: {pid: _route_rows(values[arm][pid]["items"][name], first_link)
                                         for pid in RULE_SET_IDS} for arm in ARMS},
                        "read_out": {arm: {pid: (values[arm][pid]["items"][name]["protective"] or {}).get("read_out")
                                           for pid in RULE_SET_IDS} for arm in ARMS}})
    shared_names = {s["name"] for s in sharing}
    moved: dict[str, list] = {}
    for pid in RULE_SET_IDS:
        rows = []
        for name in sorted(names):
            if name in shared_names:
                continue
            r = row(name, pid)
            if abs(r[R_SCORE_OFF] - r[R_SCORE_ON]) > SAME or r[R_RANK_OFF] != r[R_RANK_ON]:
                rows.append([name, *r])
        moved[pid] = rows
    pool = set(names) | {e["name"] for e in off.get("not_scored") or ()}
    pooled_from = {link["from"] for p in papers for link in p["links"] if link["kind"] == "drugage"}
    cited_from = {link["from"] for p in papers for link in p["links"] if link["kind"] != "drugage"}
    # its pooled link is in the unit and no other link of it names the paper: nothing of it can share
    joined_only = sorted(pooled_from - cited_from)
    # both of its links are in the unit, but here its animal route is not in the score, so nothing is shared
    not_counted = sorted((pooled_from & cited_from & set(names)) - shared_names)
    return {"items": len(names), "not_scored": len(off.get("not_scored") or ()), "papers": papers, "sharing": sharing,
            "moved": moved,
            "joined_without_a_second_route": [{"name": n, "in_pool": n in pool, "ranked": n in set(names)}
                                              for n in joined_only],
            "both_links_but_one_route_counted": not_counted,
            # not kept in the file: every item's rank and score without the switch, for the comparison with G2
            "_without": {pid: [[name, values["off"][pid]["items"][name]["rank"], _r(values["off"][pid]["items"][name]["score"])]
                               for name in names] for pid in RULE_SET_IDS}}


# ── the summary: computed from the records alone ────────────────────────────────

def g2_difference(without: dict[str, dict], kb_versions: Sequence[str], g2: Optional[dict]) -> dict:
    """How far the rankings without the switch ({case id: {rule set: [[name, rank, score]]}}) are from the ones the
    trace comparison recorded before this change (the same cases, the same knowledge base): the largest score difference
    and the number of ranks that differ, over every case, rule set and item. `compared: False` with the reason when the
    two cannot be compared. A record of the run, not recomputed by `--check` alone."""
    if g2 is None:
        return {"compared": False, "why": f"{G2_RESULTS.name} is not there"}
    if sorted(g2.get("kb_versions") or ()) != sorted(kb_versions):
        return {"compared": False, "why": "the trace comparison was recorded on another knowledge-base version"}
    theirs = {c["case_id"]: c for c in g2["cases"]}
    worst, ranks, places = 0.0, 0, 0
    for case_id, mine in without.items():
        if case_id not in theirs:
            return {"compared": False, "why": f"the trace comparison has no case {case_id}"}
        profile = g2["profiles"][theirs[case_id]["profile"]]
        for pid in RULE_SET_IDS:
            recorded = {name: row for (name, _, _), row in zip(profile["items"], profile["rule_sets"][pid])}
            if sorted(recorded) != sorted(name for name, _, _ in mine[pid]):
                return {"compared": False, "why": f"{case_id}: the two runs rank different items"}
            for name, rank, score in mine[pid]:
                places += 1
                worst = max(worst, abs(score - recorded[name][tc.C_SCORE]))
                ranks += int(rank != recorded[name][tc.C_RANK])
    return {"compared": True, "cases": len(without), "places": places, "max_score_difference": _r(worst),
            "ranks_that_differ": ranks}


def summarise(results: dict) -> dict:
    """Everything the page says in numbers, from the records."""
    cases = results["cases"]
    profiles = results["profiles"]
    papers = {}
    for p in profiles.values():
        for paper in p["papers"]:
            papers.setdefault(paper["paper"], paper)
    compounds: dict[str, dict] = {}
    for case in cases:
        for s in profiles[case["profile"]]["sharing"]:
            c = compounds.setdefault(s["name"], {"name": s["name"], "display_name": s["display_name"],
                                                 "section": s["section"], "papers": sorted(s["papers"]),
                                                 "papers_pooled": len(s["papers_pooled"]), "cases": 0,
                                                 "cases_ranked_with_one_route_counted": 0,
                                                 "rule_sets": {pid: {"cases_score_moved": 0, "cases_rank_moved": 0,
                                                                     "change": [], "rank_before": [], "rank_after": []}
                                                               for pid in RULE_SET_IDS}})
            c["cases"] += 1
            for pid in RULE_SET_IDS:
                row, into = s["rule_sets"][pid], c["rule_sets"][pid]
                change = row[R_SCORE_ON] - row[R_SCORE_OFF]
                into["cases_score_moved"] += int(abs(change) > SAME)
                into["cases_rank_moved"] += int(row[R_RANK_OFF] != row[R_RANK_ON])
                into["change"].append(change)
                into["rank_before"].append(row[R_RANK_OFF])
                into["rank_after"].append(row[R_RANK_ON])
    for case in cases:
        for name in profiles[case["profile"]]["both_links_but_one_route_counted"]:
            if name in compounds:
                compounds[name]["cases_ranked_with_one_route_counted"] += 1
    for c in compounds.values():
        for pid in RULE_SET_IDS:
            into = c["rule_sets"][pid]
            into["largest_fall"] = _r(min(into.pop("change")))
            into["rank_before"] = [min(into["rank_before"]), max(into["rank_before"])]
            into["rank_after"] = [min(into["rank_after"]), max(into["rank_after"])]
    others = {}
    for pid in RULE_SET_IDS:
        names: dict[str, int] = {}
        score_moved = 0
        steps: list[int] = []
        for case in cases:
            for name, *row in profiles[case["profile"]]["moved"][pid]:
                names[name] = names.get(name, 0) + 1
                score_moved += int(abs(row[R_SCORE_OFF] - row[R_SCORE_ON]) > SAME)
                steps.append(row[R_RANK_OFF] - row[R_RANK_ON])
        others[pid] = {"items": len(names), "places": sum(names.values()), "score_moved": score_moved,
                       "names": sorted(names), "places_gained": [min(steps), max(steps)] if steps else None}
    joined_only: dict[str, dict] = {}
    for case in cases:
        for j in profiles[case["profile"]]["joined_without_a_second_route"]:
            into = joined_only.setdefault(j["name"], {"name": j["name"], "in_pool": False, "ranked_in_cases": 0})
            into["in_pool"] = into["in_pool"] or j["in_pool"]
            into["ranked_in_cases"] += int(j["ranked"])
    demo = next((profiles[c["profile"]] for c in cases if c["case_id"] == DEMO_CASE), None)
    return {"cases": len(cases), "profiles": len(profiles),
            "cases_animal_lifespan_in_score": sum(1 for c in cases if c["animal_lifespan_in_score"]),
            "items_ranked": [min(c["items"] for c in cases), max(c["items"] for c in cases)],
            "papers": [papers[k] for k in sorted(papers)],
            "compounds": [compounds[k] for k in sorted(compounds)],
            "other_items_moved": others,
            "joined_without_a_second_route": [joined_only[k] for k in sorted(joined_only)],
            "demo": None if demo is None else {"case_id": DEMO_CASE, "items": demo["items"], "sharing": demo["sharing"]}}


# ── the whole run ───────────────────────────────────────────────────────────────

def _load_g2() -> Optional[dict]:
    return json.loads(G2_RESULTS.read_text(encoding="utf-8")) if G2_RESULTS.is_file() else None


def fetch(request: dict, path: Path, mode: str, url: Optional[str], reuse: bool) -> dict:
    try:
        return tc.fetch(request, path, mode, url, reuse)
    except tc.ComparisonError as exc:
        raise ReportError(str(exc)) from None


def run(mode: str = "python", url: Optional[str] = None, label: str = LABEL, reuse: bool = False,
        runs_dir: Path = RUNS_DIR, limit: Optional[int] = None, quiet: bool = False) -> dict:
    stale_lines = check_inventory()
    if stale_lines:
        raise ReportError("the inventory names code that is no longer there: " + "; ".join(stale_lines))
    rows, source = load_pc_rows()
    cases = build_cases(rows)
    if limit:
        cases = cases[:limit]
    store = Path(runs_dir) / label / "responses"
    profiles: dict[str, dict] = {}
    by_content: dict[str, str] = {}
    case_rows: list[dict] = []
    engines: dict[str, int] = {}
    constants: dict = {}
    without: dict[str, dict] = {}
    for case in cases:
        off = fetch(case.request, store / "off" / f"{case.case_id}.json", mode, url, reuse)
        on = fetch({**case.request, FLAG: True}, store / "on" / f"{case.case_id}.json", mode, url, reuse)
        try:
            record = case_record(off, on)
        except ReportError as exc:
            raise ReportError(f"{case.case_id}: {exc}") from None
        without[case.case_id] = record.pop("_without")
        content = json.dumps(record, sort_keys=True)
        if content not in by_content:
            by_content[content] = f"p{len(by_content) + 1}"
            profiles[by_content[content]] = record
        engine = off["engine"]
        engines[str(engine.get("kb_version"))] = engines.get(str(engine.get("kb_version")), 0) + 1
        constants = {key: engine.get(key) for key in ("runtime", "chainer", "ranker", "ruleset", "chain_confidence",
                                                      "leak", "discount")}
        case_rows.append({"case_id": case.case_id, "sex": case.sex, "window": case.window, "pc_groups": case.pc_groups,
                          "request": case.request, "items": record["items"],
                          "animal_lifespan_in_score": bool(engine.get("mortality_in_score")),
                          "profile": by_content[content]})
        if not quiet:
            print(f"{case.case_id}: {record['items']} items, {len(record['sharing'])} share a paper, profile "
                  f"{by_content[content]}", flush=True)
    if not case_rows:
        raise ReportError("no case was ranked")
    probe = {"engine": constants}
    results: dict = {
        "generated_by": GENERATED_BY, "source": source, "label": label, "switch": FLAG, "demo_case": DEMO_CASE,
        "kb_versions": engines, "engine": constants,
        "rule_sets": [{"id": rs["id"], **tc.policies(probe, constants.get("discount") or 0.9)[rs["id"]].describe()}
                      for rs in RULE_SETS],
        "columns": COLUMNS,
        "knowledge_base": read_knowledge_base(),
        "inventory": [{k: row[k] for k in ("file", "where", "does", "served", "note")} for row in INVENTORY],
        "without_the_switch_against_the_trace_comparison": g2_difference(without, sorted(engines), _load_g2()),
        "profiles": profiles, "cases": case_rows,
    }
    results["summary"] = summarise(results)
    return json.loads(dumps(results))        # what the file holds, so a number here is a number there


# ── the Markdown ────────────────────────────────────────────────────────────────

def _f(x: Optional[float], digits: int = 6) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _signed(x: float) -> str:
    return "0" if abs(x) <= SAME else f"{x:+.6f}"


def _span(pair: Sequence[int]) -> str:
    return str(pair[0]) if pair[0] == pair[1] else f"{pair[0]} to {pair[1]}"


def _plural(n: int, one: str, many: Optional[str] = None) -> str:
    return f"{n} {one if n == 1 else (many or one + 's')}"


def _route_cell(rows: list[list]) -> str:
    def one(r: list) -> str:
        what = "the direct link" if r[2] == 1 else f"the {tc.KIND_WORDS.get(r[1], r[1])} route"
        return f"{what} on {r[6]} ({r[3]:.4f}, {r[4]:.4f})"
    taken = [one(r) for r in rows if r[5]]
    left = [one(r) for r in rows if not r[5]]
    return "; ".join(taken) + (". **Left out:** " + "; ".join(left) if left else "")


def _name(c: dict) -> str:
    return f"`{c['name']}`" if c["display_name"] == c["name"] else f"{c['display_name']} (`{c['name']}`)"


def render(results: dict) -> str:
    s = results["summary"]
    kb = results["knowledge_base"]
    out: list[str] = []
    add = out.append
    n_cases = s["cases"]
    compounds = s["compounds"]
    papers = s["papers"]
    add("# One paper, two spellings: what the ranking does when a paper is one study")
    add("")
    add(f"Generated by `{GENERATED_BY}` from two rankings of each of the {n_cases} cardiovascular cases and from the "
        f"knowledge-base files. Do not edit by hand. Item G13 of `docs/atlas_pln/ACTION_POINTS.md`.")
    add("")
    add(f"**The switch stays off.** The corrected behaviour is behind the request field `{results['switch']}`, which is "
        "false by default, and a request that does not set it is answered exactly as before. It stays off until the "
        "owners decide whether a mouse experiment and a human cohort reported in one paper are one observation or two "
        "(decision 2 of the action-point list). That is not a side question here: "
        + (" ".join(f"{b['paper']} reports both. The knowledge base holds it as {_plural(b['drugage_rows'], 'DrugAge row')} "
                    f"in {', '.join(sp.replace('_', ' ') for sp in b['drugage_species'])} and as the source of "
                    + ", ".join(sorted({f"a `{h['source_kind']}` link ({h['from']} → {h['to']})" for h in b["atlas"]
                                        if h["fact"] == "EffectSource"})) + "."
                    for b in kb["named_both_ways"]) or "no paper is named in both spellings today."))
    add("")
    add("## The answer")
    add("")
    both = kb["named_both_ways"]
    add(f"- **{_plural(len(both), 'paper')} in the whole knowledge base {'is' if len(both) == 1 else 'are'} named in "
        f"both spellings**"
        + (f": {', '.join(b['paper'] for b in both)}." if both else ".")
        + f" The Atlas files cite {kb['spellings']['papers_cited_in_references']} PubMed papers and the DrugAge build "
          f"holds {kb['drugage_papers']}; the count is over every risk area, not only the cardiovascular one.")
    if compounds:
        names = ", ".join(_name(c) for c in compounds)
        add(f"- **{_plural(len(compounds), 'compound')} of the cardiovascular pool {'has' if len(compounds) == 1 else 'have'} "
            f"routes that share a paper across the two spellings: {names}.** No other ranked item has two counted routes "
            "on one such paper.")
    else:
        add("- **No compound of the cardiovascular pool has two counted routes on one such paper.**")
    for c in compounds:
        base = c["rule_sets"][tc.BASE]
        rest = c["cases_ranked_with_one_route_counted"]
        ranked = f"all {n_cases}" if c["cases"] + rest == n_cases else f"{c['cases'] + rest} of the {n_cases}"
        add(f"- {c['display_name']} is ranked in {ranked} cases. In {c['cases']} its "
            "animal-lifespan route is in the score and shares the paper with its direct link"
            + (f"; in the other {rest} the animal route is not in the score (the disease is not a cause of death in the "
               "requested PC rows), nothing is shared and nothing moves." if rest else "."))
        every = (f"all {c['cases']} of those cases" if base["cases_score_moved"] == c["cases"] else
                 f"{base['cases_score_moved']} of those {c['cases']} cases")
        add(f"- **Under today's rule set (`legacy`)** its score falls by {abs(base['largest_fall']):.6f} in {every}, and "
            f"its rank goes from {_span(base['rank_before'])} to {_span(base['rank_after'])}.")
        k1 = c["rule_sets"].get("beta_variance k=1")
        if k1 is not None:
            add(f"- **Under `beta_variance` at k = 1**, where {c['display_name']} is ranked {_span(k1['rank_before'])}, "
                f"its score moves in {k1['cases_score_moved']} of {c['cases']} cases and its rank in "
                f"{k1['cases_rank_moved']}: it is still ranked {_span(k1['rank_after'])} with the switch on, because that "
                "score is read from the animal-lifespan route alone.")
    moved_any = sum(v["places"] for v in s["other_items_moved"].values())
    score_any = sum(v["score_moved"] for v in s["other_items_moved"].values())
    add("- **Other items.** " + (
        "No other item's score or rank changes under any rule set." if not moved_any else
        f"{'No' if not score_any else score_any} other item's score changes. Ranks shift as the compound above falls "
        "past: "
        + "; ".join(f"under `{pid}` {_plural(v['items'], 'other item')} "
                    f"{'moves' if v['items'] == 1 else 'move'} up by {_span(v['places_gained'])} "
                    f"{'place' if v['places_gained'] == [1, 1] else 'places'}"
                    for pid, v in s["other_items_moved"].items() if v["places"]) + "."))
    g2 = results["without_the_switch_against_the_trace_comparison"]
    if g2["compared"]:
        add(f"- **With the switch off nothing changed.** The rankings without the switch were compared with the ones "
            f"the trace comparison recorded before this change (`{G2_RESULTS.name}`, the same cases and knowledge-base "
            f"version): over {g2['places']:,} places (case × rule set × item) the largest score difference is "
            f"{g2['max_score_difference']:.1e} and {g2['ranks_that_differ']} ranks differ.")
    else:
        add(f"- The rankings without the switch were not compared with the trace comparison's: {g2['why']}.")
    add("")
    add("## What was wrong")
    add("")
    add("Every link names its study, and the read-out does not revise two routes together when they rest on one study: "
        "the better one stands and the other is left out. The ranker decides \"one study\" by giving links *evidence "
        "units* (`AtlasStep._evidence_units` in `pln_chat/core/atlas_ranker.py`): links that an `EvidenceId` fact puts "
        "on one study share a unit, and two routes are independent when their units are disjoint.")
    add("")
    add("A paper's id is written three ways:")
    add("")
    add("| Written by | As | Kind of atom |")
    add("|---|---|---|")
    for who, what, kind in WRITERS:
        add(f"| {who} | {what} | {kind} |")
    add("")
    add("A candidate's DrugAge rows are pooled into one link, compound → animal lifespan, which carries its papers as "
        "`PMID_<number>`. That link took no part in the grouping at all: no `EvidenceId` names it, and its papers were "
        "never compared with an Atlas id. So a paper behind both a direct link and the pooled animal link was two "
        "studies, and the two routes were revised together as independent evidence.")
    add("")
    add("## What the switch does")
    add("")
    add(f"With `{results['switch']}`, the papers of each pooled DrugAge link are read with the one normalising function "
        "(`pln_chat/core/study_ids.py`), and every other link that rests on one of them joins that link's evidence "
        "unit. A link rests on a paper when an `EvidenceId` names it or its `EffectSource` reference cites it, the rule "
        "the ranker already used for the study of a human null. Nothing else is joined, the read-out rule is untouched, "
        "and the `tv_policy` blocks follow because they read the units the ranker recorded. The response lists what was "
        f"joined in `engine.{results['switch']}.papers`.")
    add("")
    add("Two properties of the rule as built, both for the owners to weigh with decision 2:")
    add("")
    for c in compounds:
        add(f"- **The unit is the whole pooled link.** {c['display_name']}'s animal-lifespan link pools "
            f"{_plural(c['papers_pooled'], 'paper')}, and {_plural(len(c['papers']), 'is', 'are')} shared. The read-out "
            "leaves out the whole animal route, not one paper's share of it. Leaving out only the shared paper would mean "
            "pooling the DrugAge rows again without it, in `pln_chat/ontology/drugage_fold.py`.")
    add("- **Which route is left out depends on the rule set.** The better route stands. Under `legacy` that is the "
        "direct link and the animal route is left out; at k = 1 the animal route is the better one and the direct link "
        "on the same paper is left out.")
    add("")
    add("## The papers named in both spellings")
    add("")
    add("Read from the files as text, over every Atlas file and the whole DrugAge build:")
    add("")
    add("| Paper | DrugAge rows | DrugAge species | DrugAge compounds | Atlas facts that name it |")
    add("|---|---|---|---|---|")
    for b in both:
        facts = "; ".join(f"`{h['from']}` → `{h['to']}` ({h['fact']} `{h['written']}`"
                          + (f", {h['source_kind']}" if h.get("source_kind") else "") + f", `{h['at']}`)" for h in b["atlas"])
        add(f"| {b['paper']} (`{'`, `'.join(b['drugage_written'])}`) | {b['drugage_rows']} | "
            f"{', '.join(sp.replace('_', ' ') for sp in b['drugage_species'])} | "
            f"{', '.join(f'`{c}`' for c in b['drugage_compounds'])} | {facts} |")
    add("")
    add("What the engine joined when asked (the same in every case, because units are decided over all links before any "
        "candidate is looked at):")
    add("")
    add("| Paper | Link | Written | Papers the link pools |")
    add("|---|---|---|---|")
    for p in papers:
        for link in p["links"]:
            pooled = "" if link["papers_pooled"] is None else str(link["papers_pooled"])
            add(f"| {p['paper']} | `{link['from']}` → `{link['to']}` ({link['kind']}) | "
                f"`{'`, `'.join(link['written'])}` | {pooled} |")
    add("")
    for j in s["joined_without_a_second_route"]:
        where = (f"ranked in {j['ranked_in_cases']} of {n_cases} cases" if j["ranked_in_cases"] else
                 "in the cardiovascular pool but never ranked" if j["in_pool"] else "not in the cardiovascular pool")
        add(f"- `{j['name']}` ({where}): its pooled link joins the unit because its rows are in the same paper, and no "
            "other link of it names that paper, so none of its routes is affected.")
    if s["joined_without_a_second_route"]:
        add("")
    add("## The compounds whose routes share a paper")
    add("")
    if not compounds:
        add("None.")
        add("")
    for c in compounds:
        rest = c["cases_ranked_with_one_route_counted"]
        add(f"### {_name(c)}, {c['section']}")
        add("")
        add(f"Shared: {', '.join(c['papers'])}. Its animal-lifespan route is in the score in {c['cases']} of the "
            f"{c['cases'] + rest} cases that rank it"
            + (f"; in the other {rest} only its direct links count and neither its score nor its rank moves under any "
               "rule set" if rest else "") + f". Over those {c['cases']} cases:")
        add("")
        add("| Rule set | Cases where the score moves | Largest fall in score | Rank before | Rank after | "
            "Cases where the rank moves |")
        add("|---|---|---|---|---|---|")
        for pid in RULE_SET_IDS:
            v = c["rule_sets"][pid]
            add(f"| `{pid}` | {v['cases_score_moved']} of {c['cases']} | {abs(v['largest_fall']):.6f} | "
                f"{_span(v['rank_before'])} | {_span(v['rank_after'])} | {v['cases_rank_moved']} of {c['cases']} |")
        add("")
    demo = s["demo"]
    if demo is not None:
        request = next(c["request"] for c in results["cases"] if c["case_id"] == demo["case_id"])
        add(f"### The demo case, `{demo['case_id']}`")
        add("")
        add(f"The case shown at the 18 December call: `{json.dumps(request, ensure_ascii=False)}`, {demo['items']} ranked "
            "items. Rank is among all ranked items; a route is written with its (strength, confidence).")
        add("")
        for share in demo["sharing"]:
            add(f"**{share['display_name']}**")
            add("")
            add("| Rule set | Score before | Score after | Change | Rank before | Rank after | Rank in its section, "
                "before → after |")
            add("|---|---|---|---|---|---|---|")
            for pid in RULE_SET_IDS:
                r = share["rule_sets"][pid]
                add(f"| `{pid}` | {_f(r[R_SCORE_OFF])} | {_f(r[R_SCORE_ON])} | {_signed(r[R_SCORE_ON] - r[R_SCORE_OFF])} | "
                    f"{r[R_RANK_OFF]} | {r[R_RANK_ON]} | {r[R_SECTION_OFF]} → {r[R_SECTION_ON]} |")
            add("")
            add("| Rule set | Protective side read from, before | Routes revised together, before | Protective side read "
                "from, after | Routes revised together, after |")
            add("|---|---|---|---|---|")
            for pid in RULE_SET_IDS:
                words = {"revision": "the revision", "best_route": "the best route alone", None: "nothing"}
                add(f"| `{pid}` | {words[share['read_out']['off'][pid]]} | {_route_cell(share['routes']['off'][pid])} | "
                    f"{words[share['read_out']['on'][pid]]} | {_route_cell(share['routes']['on'][pid])} |")
            add("")
            add("A route is named by where its first link comes from. Both direct links are the same stored claim, once "
                "for each paper it cites.")
            add("")
            unchanged = [pid for pid in RULE_SET_IDS
                         if abs(share["rule_sets"][pid][R_SCORE_ON] - share["rule_sets"][pid][R_SCORE_OFF]) <= SAME]
            if unchanged:
                add(f"Where the score does not move ({', '.join(f'`{p}`' for p in unchanged)}), the side was already read "
                    "from its best route alone: a side's value is the larger of its best route and the revision, so "
                    "taking a route out of the revision changes nothing there.")
                add("")
    add("### Other items")
    add("")
    add("| Rule set | Other items whose score changed | Other items whose rank changed | Names |")
    add("|---|---|---|---|")
    for pid in RULE_SET_IDS:
        v = s["other_items_moved"][pid]
        add(f"| `{pid}` | {v['score_moved']} | {v['items']} | {', '.join(f'`{n}`' for n in v['names']) or 'none'} |")
    add("")
    add("An item listed here did not change its own score unless the first number says so; it moved because a compound "
        "above or below it did.")
    add("")
    add("## Where a study id is compared")
    add("")
    add("Every place found, in Python and in MeTTa. \"Served\" says whether it now reads ids with "
        "`pln_chat/core/study_ids.py`.")
    add("")
    add("| Where | What it does with the id | Served | Note |")
    add("|---|---|---|---|")
    for row in results["inventory"]:
        add(f"| `{row['file']}`, {row['where']} | {row['does']} | {row['served']} | {row['note']} |")
    add("")
    sp = kb["spellings"]
    add(f"The files today: {sp['evidence_id_pubmed']} `EvidenceId` facts name a PubMed paper, "
        f"{sp['evidence_id_pubmed_not_canonical']} of them in a spelling other than `PMID:<number>`, and "
        f"{sp['evidence_id_other']} name a study of another scheme (a ChEMBL phase, a label), which is compared as "
        f"written. {sp['human_null_bare_number']} of {sp['human_null']} `HumanNull` facts hold a bare number. "
        f"{sp['citations_not_canonical']} citations in a reference are spelled other than `PMID:<number>`. "
        f"The DrugAge build has {kb['drugage_rows']:,} rows in {kb['drugage_papers']:,} papers, "
        f"{kb['drugage_spelled_other_than_PMID_']} spelled other than `PMID_<number>`, and "
        f"{kb['drugage_rows_without_a_pubmed_id']} rows without a PubMed number. So the wider reading changes no "
        "comparison made today; `tests/test_atlas_study_ids.py` holds that on the files.")
    add("")
    add("### Inside the engine")
    add("")
    add("No MeTTa rule compares a study id. The engine does three things with them, and each hands text to Python:")
    add("")
    add("- `(match &self (EvidenceId $a $b $i) ...)`, asked by `_evidence_units`, returns the id strings;")
    add("- `atlas-human-null` in `atlas_ranking.metta` returns a null's id and tier;")
    add("- `(match &self (, (UsesIntervention $r $cmp) (ReportedIn $r $p)) ...)`, asked by the chainer's reader, returns "
        "each DrugAge row's paper symbol.")
    add("")
    add("The comparison the engine does make is `StampDisjoint` (`vendor/pln_fork/lib_pln_restricted.metta`), called by "
        "`atlas-combine-into` and `atlas-revise-nulls` in `atlas_ranking.metta`. It compares the integer evidence units "
        "Python passes in with each route, element by element. So the gap was in what Python called one unit, and the "
        "fix needs no change in the engine or in any `.metta` file.")
    add("")
    add("If the comparison were to move into the engine, three things would have to change:")
    add("")
    add("1. **One spelling at the source.** `PMID_27841876` is a symbol and `\"PMID:27841876\"` is a string, and a "
        "`match` never unifies the two. Either `drugage_etl.py` or the Atlas builders would have to write the other's "
        "form, or a generated bridging fact would have to pair them. Each changes the loaded text, so the "
        "knowledge-base version changes and the recorded pages and fixtures have to be recorded again.")
    add("2. **A relation from a link to its papers.** The engine has `EvidenceId` for some Atlas links and nothing for "
        "the pooled DrugAge link, whose papers exist only on the Python side after the fold. The fold's result would "
        "have to be asserted as facts.")
    add("3. **Units by study in the library.** `StampDisjoint` knows evidence ids, one per link. Deciding independence "
        "by study there means stamping a derivation with study ids in place of link ids, which is a change to the "
        "vendored library's stamps, not to the read-out file.")
    add("")
    add("## Reported, not changed")
    add("")
    sym = kb["symbol"]
    add(f"**The symbol `{sym['symbol']}` for colchicine.** It is written {sym['mentions']:,} times in {sym['files']} "
        "tracked files, so it was not renamed:")
    add("")
    for kind, files in sym["by_kind"].items():
        shown = ", ".join(f"`{f}`" for f in files[:6]) + (f" and {len(files) - 6} more" if len(files) > 6 else "")
        add(f"- {kind}: {_plural(len(files), 'file')} ({shown})")
    add("")
    add("Renaming it is a change to the knowledge-base text (the version changes), to the name tables, to the safety "
        "tables and to every recorded page. Users do not see the symbol: the display name is read from `DisplayName`.")
    add("")
    add("**A claim stored more than once.** "
        + (f"{_plural(len(kb['claims_stored_twice']), 'claim')} in the Atlas files:" if kb["claims_stored_twice"]
           else "None in the Atlas files."))
    add("")
    for claim in kb["claims_stored_twice"]:
        add(f"- `{claim['claim']}`, {claim['stored']} times (`{'`, `'.join(claim['at'])}`), citing "
            + " and ".join(f"`{c}`" for c in claim["citations"]) + ". The ranker loads the claim once and gives each "
            "distinct citation a link and an evidence unit of its own (`_attach_support`), so the copies count as "
            "independent studies of equal weight. Whether two cohorts with one stored truth value should be two links "
            "or one link with pooled counts is decision 2 again. The build writes one row per citation on purpose, for "
            "hold-out by study, so nothing was removed.")
    if kb["claims_stored_twice"]:
        add("")
    unlinked = kb["cited_by_two_links_without_evidence_id"]
    add(f"**The same gap in one spelling.** {_plural(len(unlinked), 'paper')} "
        f"{'is' if len(unlinked) == 1 else 'are'} cited by two or more Atlas links with no `EvidenceId` that puts those "
        "links on one study, so those links are separate units today and with the switch:")
    add("")
    if unlinked:
        add("| Paper | Links that cite it | One starting node |")
        add("|---|---|---|")
        for u in unlinked:
            add(f"| {u['paper']} | {'; '.join(f'`{x}`' for x in u['links'])} | {'yes' if u['one_start'] else 'no'} |")
        add("")
        add("Where the links leave one node for two subtypes of a disease, a candidate's two routes through them would "
            "be revised together. None is on a counted route of the cardiovascular cases today (the trace comparison "
            "found no counted route through a mechanism). The switch does not join them: grouping Atlas links is what "
            "`EvidenceId` is for, and adding the missing facts is a change to a `.metta` file.")
        add("")
    add("**The redundant spelling fix in the backtest.** `scripts/atlas/eval/backtest.py` rewrites `PMID_` to `PMID:` "
        "before calling the ranker's `study_id`; the shared function now reads both, so the rewrite does nothing. Left "
        "in place because the backtest's tests are outside this change.")
    add("")
    add("## How this was made")
    add("")
    versions = ", ".join(f"`{v[:12]}` ({n} cases)" for v, n in sorted(results["kb_versions"].items()))
    add(f"- Knowledge-base version {versions}; {s['profiles']} distinct sets of records among the {n_cases} cases; "
        f"{s['cases_animal_lifespan_in_score']} cases have animal lifespan in the score; {_span(s['items_ranked'])} "
        "ranked items per case.")
    add(f"- Each case is ranked twice by the ranker itself (`{results['engine']['runtime']}`, `{results['engine']['chainer']}` "
        "chainer), once as today and once with the switch; each response is then valued under each rule set by "
        "`core.atlas_tv`, as `POST /atlas/rank` does for `tv_policy`. Scores are compared to "
        f"{SAME:.0e}.")
    add(f"- Regenerate: `PLN_WORKER_POOL_SIZE=0 python -m {GENERATED_BY[:-3].replace('/', '.')}` from the repository "
        "root (about ten minutes; `--reuse` values the stored responses). `--check` needs no engine and proves the page "
        f"is what `{RESULTS.name}` renders; `--check --engine` ranks again.")
    add("- Tests: `tests/test_atlas_study_ids.py`.")
    add("")
    return "\n".join(out)


def stale(results: dict, report: Path = REPORT, results_path: Path = RESULTS) -> list[str]:
    """The files on disk that are not what `results` gives."""
    out = []
    if not Path(results_path).is_file() or Path(results_path).read_text(encoding="utf-8") != dumps(results):
        out.append(str(results_path))
    if not Path(report).is_file() or Path(report).read_text(encoding="utf-8") != render(results):
        out.append(str(report))
    return out


def recorded(results_path: Path = RESULTS) -> dict:
    """The committed JSON with its summary computed again from its own records."""
    held = json.loads(Path(results_path).read_text(encoding="utf-8"))
    return json.loads(dumps({**held, "summary": summarise(held)}))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("python", "http"), default="python")
    ap.add_argument("--url", default=None)
    ap.add_argument("--label", default=LABEL, help="run directory under docs/atlas_pln/eval/runs/")
    ap.add_argument("--reuse", action="store_true", help="value the responses stored by an earlier run of this label")
    ap.add_argument("--limit", type=int, default=None, help="only the first N cases (a dry run; write elsewhere)")
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--json", default=str(RESULTS))
    ap.add_argument("--runs-dir", default=str(RUNS_DIR))
    ap.add_argument("--check", action="store_true",
                    help="write nothing; exit 1 if a file on disk differs. Alone: the summary and the page from the "
                         "JSON's own records (no engine). With --engine: everything from a fresh ranking")
    ap.add_argument("--engine", action="store_true", help="with --check: rank the cases again")
    return ap


def main(argv: Optional[list[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    report, results_path = Path(args.report), Path(args.json)
    try:
        if args.check and not args.engine:
            if not results_path.is_file():
                print(f"not there: {results_path}", file=sys.stderr)
                return 1
            problems = check_inventory()
            if problems:
                print("the inventory is stale: " + "; ".join(problems), file=sys.stderr)
                return 1
            results = recorded(results_path)
        else:
            results = run(mode=args.mode, url=args.url, label=args.label, reuse=args.reuse,
                          runs_dir=Path(args.runs_dir), limit=args.limit)
    except ReportError as exc:
        print(f"study id report failed: {exc}", file=sys.stderr)
        return 2
    if args.check:
        differs = stale(results, report, results_path)
        if differs:
            print("not up to date: " + ", ".join(differs), file=sys.stderr)
            return 1
        print("up to date")
        return 0
    results_path.parent.mkdir(parents=True, exist_ok=True)
    results_path.write_text(dumps(results), encoding="utf-8")
    report.write_text(render(results), encoding="utf-8")
    print(f"wrote {report} and {results_path} ({len(results['cases'])} cases, {len(results['profiles'])} distinct)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
