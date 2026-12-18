"""The link-types page for the PLN team (docs/atlas_pln/LINK_TYPES.md, scripts/atlas/link_types.py).

What is pinned:

* the page regenerates byte for byte from the knowledge-base files and the committed record, twice, and `--check` passes;
* the counts of Table 1 and of section 6, recounted here with a line pattern and node-name prefixes only, without the
  page builder's reader: the `Effect` atoms per kind, sign and file, and every fact with no truth value;
* every example atom of Table 3 is the line of the file the table names, and the statement beside it is the stored
  strength through q = leak + (1 - leak) s with the stored confidence;
* every rule application printed on the page (the rosuvastatin route, the mechanism chain, the rapamycin route) follows
  the formulas of the vendored library, recomputed here: Modus Ponens (f1 f2 + 0.02 (1 - f1), c1 c2) and negation 1 - s;
* the read-out of each printed route is the product of its links' strengths, and the chain's confidence is the
  library's times the discount per extra link;
* the restricted library keeps 3 of the 17 inference rules, the three the page names;
* what the page says about who reads a fact: a head it calls "matched by a query" is named in `atlas_ranking.metta` or
  the ranker, and "not loaded" means exactly the ranker's `PROVENANCE_HEADS`;
* a record that no longer fits the files is refused, not printed;
* the page names the facts the brief asked for, has the section on what could not be verified, and ends with the open
  question for decision 4;
* with PeTTa: the committed record is what the engine returns today.

    pytest tests/test_atlas_link_types.py -q
"""
from __future__ import annotations

import copy
import json
import math
import re
import sys
from collections import Counter
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
for _p in (str(REPO), str(REPO / "pln_chat")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from scripts.atlas import link_types as lt  # noqa: E402
from core import atlas_ranker as ar  # noqa: E402
from core.metta_runtime import PettaRuntime  # noqa: E402
from kb_layout import curated_metta_paths  # noqa: E402

LEAK = 0.02
EFFECT_LINE = re.compile(r"^\(Effect (\S+) (\S+) (Pos|Neg) \(stv ([0-9.]+) ([0-9.]+)\)\)\s*$")
FACT_LINE = re.compile(r"^\(([A-Za-z][A-Za-z0-9]*)[ )]")
PREFIXES = ("Gene_", "Pathway_", "Mech_", "Biomarker_")
#: Table 1's kinds by node-name prefix alone ("" is a name with none of the four prefixes: a compound or a disease)
KIND_LABELS = {("", "Gene_"): "compound to gene", ("Gene_", "Pathway_"): "gene to pathway",
               ("Pathway_", "Mech_"): "pathway to mechanism", ("Mech_", ""): "mechanism to disease",
               ("", ""): "compound to disease", ("", "Biomarker_"): "compound to biomarker",
               ("Biomarker_", ""): "biomarker to disease"}


def _real_petta_available() -> bool:
    try:
        return PettaRuntime().available() and PettaRuntime().run_program("", ["!(+ 1 2)"]) == [["3"]]
    except Exception:
        return False


REAL_PETTA = _real_petta_available()
requires_petta = pytest.mark.skipif(not REAL_PETTA, reason="PeTTa is not installed here (bash scripts/setup_petta.sh)")


@pytest.fixture(scope="module")
def page() -> str:
    return lt.PAGE.read_text(encoding="utf-8")


@pytest.fixture(scope="module")
def record() -> dict:
    return json.loads(lt.RECORD.read_text(encoding="utf-8"))


@pytest.fixture(scope="module")
def atlas_lines() -> dict[str, list[str]]:
    """file name -> its lines, for the Atlas files, read here from the committed knowledge base."""
    paths = {p.name: p for p in curated_metta_paths(REPO)}
    return {name: paths[name].read_text(encoding="utf-8").split("\n") for name in lt.ATLAS_FILES}


def _prefix(name: str) -> str:
    return next((p for p in PREFIXES if name.startswith(p)), "")


def _int(cell: str) -> int:
    return int(cell.replace(",", ""))


def _rows(page: str, start: str, stop: str) -> list[list[str]]:
    """The body rows of the markdown tables between two markers of the page, as lists of cells."""
    part = page[page.index(start):page.index(stop)]
    rows = [[c.strip() for c in line.strip().strip("|").split("|")] for line in part.split("\n") if line.startswith("|")]
    return [r for r in rows if not set("".join(r)) <= set("-: ") and not (r[0] in ("Kind", "Fact", "Link") or r[0].startswith("Kind "))]


# ── the page is what the script builds ───────────────────────────────────────────────────────────────────────────────

def test_the_page_regenerates_byte_for_byte(page):
    first, second = lt.build(), lt.build()
    assert first == second
    assert first == page
    assert lt.main(["--check"]) == 0


def test_the_record_is_of_the_request_the_brief_names(record):
    assert record["schema"] == lt.RECORD_SCHEMA
    assert record["request"] == {"disease": "CardiovascularDisease", "sex": "M", "pc_groups": ["PC1M"], "trace_level": 2}
    assert record["engine"]["chainer"] == "pln" and record["engine"]["ruleset"] == "restricted"
    assert record["engine"]["complete"] is True and record["engine"]["leak"] == LEAK


# ── counts, recounted without the builder ────────────────────────────────────────────────────────────────────────────

def test_table_1_equals_a_recount_of_the_effect_atoms(page, atlas_lines):
    links, signs, files = Counter(), Counter(), Counter()
    for name, lines in atlas_lines.items():
        for line in lines:
            if not line.startswith("(Effect "):
                continue
            m = EFFECT_LINE.match(line)
            assert m, f"an Effect atom the one-line pattern does not read: {name}: {line}"
            label = KIND_LABELS[(_prefix(m.group(1)), _prefix(m.group(2)))]
            links[label] += 1
            signs[(label, m.group(3))] += 1
            files[(label, name)] += 1
    rows = _rows(page, "**Table 1.", "**Table 2.")
    assert len(rows) == len(KIND_LABELS) == 7
    seen = set()
    for row in rows:
        label = row[0].split(":")[0]
        seen.add(label)
        assert _int(row[1]) == links[label], label
        assert (_int(row[2]), _int(row[3])) == (signs[(label, "Neg")], signs[(label, "Pos")]), label
        per_file = {m.group(1): _int(m.group(2)) for m in re.finditer(r"`([a-z0-9_]+\.metta)` ([0-9,]+)", row[6])}
        assert per_file == {f: n for (lab, f), n in files.items() if lab == label}, label
        notes = sum(_int(n) for n in re.findall(r"[A-Za-z]+ ([0-9,]+)", row[5]))
        assert notes == links[label], f"{label}: the source notes do not add up to the links"
    assert seen == set(KIND_LABELS.values())
    total, neg, pos = sum(links.values()), sum(n for (_, s), n in signs.items() if s == "Neg"), \
        sum(n for (_, s), n in signs.items() if s == "Pos")
    assert f"{total:,} `Effect` atoms in the Atlas files: {neg:,} `Neg`, {pos:,} `Pos`" in page
    assert f"The Atlas files store {total:,} of them, in 7 kinds" in page


def test_every_effect_atom_is_followed_by_its_source_note(atlas_lines):
    for name, lines in atlas_lines.items():
        for i, line in enumerate(lines):
            if line.startswith("(Effect "):
                m = EFFECT_LINE.match(line)
                assert lines[i + 1].startswith(f"(EffectSource {m.group(1)} {m.group(2)} "), f"{name}:{i + 1}"


def test_table_2_tiers_and_strengths_equal_a_recount(page, atlas_lines):
    tiers = lt.Stored().tiers()
    by_number = {}
    for tier, number in tiers.items():
        by_number.setdefault(float(number), set()).add(tier)
    strengths, tier_links = Counter(), Counter()
    for name, lines in atlas_lines.items():
        for i, line in enumerate(lines):
            m = EFFECT_LINE.match(line) if line.startswith("(Effect ") else None
            if not m:
                continue
            label = KIND_LABELS[(_prefix(m.group(1)), _prefix(m.group(2)))]
            strengths[(label, float(m.group(4)))] += 1
            tier = re.search(r"\(EvidenceTier ([A-Za-z_]+)\)", lines[i + 1])
            named = tier.group(1) if tier else next(t for t in tiers if re.search(rf"\b{t}\b", lines[i + 1]))
            assert named in by_number[float(m.group(5))], f"{name}:{i + 1}: the confidence is not the tier's number"
            tier_links[(label, named)] += 1
    for row in _rows(page, "**Table 2.", "### Links built when a request arrives"):
        label = row[0]
        printed = {m.group(1): _int(m.group(2)) for m in re.finditer(r"`([A-Za-z_]+)` [0-9.]+ \(([0-9,]+)\)", row[4])}
        assert printed == {t: n for (lab, t), n in tier_links.items() if lab == label}, label
        for value, count in re.findall(r"(?<![0-9.])([0-9]\.[0-9]+) \(([0-9,]+)\)", row[2]):
            assert strengths[(label, float(value))] == _int(count), (label, value)
    floor = sum(n for (_, s), n in strengths.items() if s == 0.5)
    total = sum(strengths.values())
    assert f"{floor:,} of the {total:,} links ({round(100 * floor / total)}%) carry the strength 0.5" in page
    assert f"{round(100 * floor / total)}% of stored links carry the floor 0.5" in page


def test_section_6_equals_a_recount_of_the_facts(page, atlas_lines):
    counted = Counter()
    for lines in atlas_lines.values():
        for line in lines:
            m = FACT_LINE.match(line)
            if m and m.group(1) != "Effect":
                counted[m.group(1)] += 1
    rows = _rows(page, "## 6. Facts that carry no truth value", "Three of these deserve a sentence each")
    printed = {row[0].strip("`"): _int(row[1]) for row in rows}
    assert len(printed) == len(rows), "a fact is listed twice"
    assert printed == {head: counted[head] for head in printed}
    assert set(printed) == set(lt.FACTS)
    # nothing with a capitalised head at the start of a line is left out, bar the link itself
    assert {h for h in counted if h[0].isupper()} == set(printed)
    assert f"The Atlas files hold {sum(printed.values()):,} facts of {len(printed)} kinds" in page
    for head in ("Inheritance", "PCMechanism", "BiomarkerRelevance", "EvidenceId"):
        assert head in printed


def test_the_loaded_column_and_the_reader_groups_hold_against_the_code(page):
    ranking = (REPO / "atlas_ranking.metta") if (REPO / "atlas_ranking.metta").is_file() else None
    paths = {p.name: p for p in curated_metta_paths(REPO)}
    rules = (ranking or paths["atlas_ranking.metta"]).read_text(encoding="utf-8")
    ranker = (REPO / "pln_chat" / "core" / "atlas_ranker.py").read_text(encoding="utf-8")
    not_loaded = {h.strip("( ") for h in ar.PROVENANCE_HEADS}
    rows = _rows(page, "## 6. Facts that carry no truth value", "Three of these deserve a sentence each")
    for row in rows:
        head = row[0].strip("`")
        assert row[3] == ("no" if head in not_loaded else "yes"), head
    for head, (reader, _) in lt.FACTS.items():
        if reader == "engine":
            assert f"({head} " in rules or head in ranker, f"{head}: no query of the ranker names it"
            assert head not in not_loaded, f"{head}: a query cannot match a line the engine is not given"
        if reader == "none":
            assert f"({head} " not in rules, f"{head}: atlas_ranking.metta matches it"


# ── the mapping: stored atom -> statement, and the library's formulas ────────────────────────────────────────────────

def test_table_3_atoms_are_in_the_files_and_the_statements_follow(page, atlas_lines, record):
    rows = _rows(page, "**Table 3.**", "What each of these links rests on")
    assert {r[0] for r in rows} == set(KIND_LABELS.values()), "one example per stored kind"
    for label, atom, where, statement in rows:
        atom = atom.strip("`")
        name, line_no = where.strip("`").split(":")
        assert " ".join(atlas_lines[name][int(line_no) - 1].split()) == atom
        src, dst, sign, stv = re.match(r"\(Effect (\S+) (\S+) (Pos|Neg) \(stv ([0-9. ]+)\)\)$", atom).groups()
        assert KIND_LABELS[(_prefix(src), _prefix(dst))] == label
        s, c = (float(x) for x in stv.split())
        consequent = f"(State {dst})" if sign == "Pos" else f"(Not (State {dst}))"
        term, q, conf = re.match(r"`(.+)` \(([0-9.]+), ([0-9.]+)\)$", statement).groups()
        assert term == f"(Implication (State {src}) {consequent})"
        assert float(q) == pytest.approx(LEAK + (1 - LEAK) * s, abs=5e-7) and float(conf) == c
        sent = record["sentences"][f"{src} -> {dst}"]
        assert (sent["sign"], sent["strength"], sent["confidence"]) == (sign, s, c)
        assert sent["q"] == pytest.approx(LEAK + (1 - LEAK) * s, abs=1e-9)
        shape = "(Implication (State n) (State n))" if sign == "Pos" else "(Implication (State n) (Not (State n)))"
        assert re.sub(r"n[0-9]+", "n", sent["as_sent"]).startswith(f"(Sentence ({shape} (stv ")
        assert sent["as_sent"].endswith(f"({sent['id']}))")


def _printed_conclusions(record: dict) -> list[dict]:
    return [record["walk"]["conclusion"], record["animal"]["conclusion"], *record["chain"]["conclusions"]]


def test_every_printed_rule_application_follows_the_library_formulas(page, record):
    applications = 0
    for conclusion in _printed_conclusions(record):
        for step in conclusion["steps"]:
            for rule in step["rules"]:
                applications += 1
                for level in ("level1", "level0"):
                    out_s, out_c = rule["conclusion"][level]
                    if rule["rule"] == "ModusPonens":
                        (f1, c1), (f2, c2) = (p[level] for p in rule["premises"])
                        assert out_s == pytest.approx(f1 * f2 + LEAK * (1 - f1), abs=1e-9)
                        assert out_c == pytest.approx(c1 * c2, abs=1e-9)
                        antecedent, implication = (p["term"] for p in rule["premises"])
                        assert implication == f"(Implication {antecedent} {rule['conclusion']['term']})"
                    else:
                        assert rule["rule"] == "NegationElimination"
                        (premise,) = rule["premises"]
                        assert out_s == pytest.approx(1 - premise[level][0], abs=1e-9) and out_c == premise[level][1]
                        assert premise["term"] == f"(Not {rule['conclusion']['term']})"
                # the stamp of a conclusion is the premise's id 0 and the links used so far
                assert rule["conclusion"]["stamp"][0] == 0
    printed = [line for line in page.split("\n") if re.match(r"\| [0-9]+ \| (ModusPonens|NegationElimination) \|", line)]
    assert applications == len(printed), "the page prints every application of the three recorded routes, and no other"
    assert record["chain"]["check"] == {"applications": 5, "mismatched": 0, "reproduced": 5}
    assert set(record["trace"]["rules"]) == {"ModusPonens", "NegationElimination"}
    check = record["trace"]["check"]
    assert check["reproduced"] == check["applications"] == sum(record["trace"]["rules"].values()) and not check["mismatched"]
    assert record["trace"]["strength_equals_product"] == record["trace"]["conclusions"]


def test_a_route_reads_out_as_the_product_of_its_links(record):
    discount = record["engine"]["discount"]
    for conclusion in _printed_conclusions(record):
        links = [step["link"] for step in conclusion["steps"]]
        assert conclusion["strength"] == pytest.approx(math.prod(l["strength"] for l in links), abs=1e-9)
        assert conclusion["sign"] == ("Neg" if sum(l["sign"] == "Neg" for l in links) % 2 else "Pos")
        library_confidence = math.prod(l["confidence"] for l in links)
        assert conclusion["confidence"] == pytest.approx(library_confidence * discount ** (len(links) - 1), abs=1e-9)
        last = conclusion["steps"][-1]["rules"][-1]["conclusion"]
        s1, s0 = last["level1"][0], last["level0"][0]
        assert abs(s1 - s0) / (1 - LEAK) ** len(links) == pytest.approx(conclusion["strength"], abs=1e-9)


def test_the_restricted_library_keeps_the_three_rules_the_page_names(page):
    def rules(path: Path) -> list[str]:
        """The truth function each inference rule of a library file calls: the text from one `(= (|-` to the next blank line."""
        text = path.read_text(encoding="utf-8")
        bodies = [text[m.start():text.index("\n\n", m.start())] for m in re.finditer(r"^\(= *\(\|- ", text, flags=re.M)]
        return [" ".join(re.findall(r"Truth_[A-Za-z]+", body)) for body in bodies]
    kept, every = rules(lt.LIBRARY), rules(lt.LIBRARY_FULL)
    assert len(every) == 17
    assert sorted(kept) == ["Truth_ModusPonens", "Truth_Negation", "Truth_Revision"]
    assert all(name in every for name in kept)
    text = lt.LIBRARY.read_text(encoding="utf-8")
    assert "(* 0.02 (- 1 $f1))" in text and "(* 0.02 (- 1 $f1))" in page
    assert "restricted to 3 of its 17 rules: Modus Ponens, Not-elimination and Revision" in page


# ── a stale record is refused ────────────────────────────────────────────────────────────────────────────────────────

@pytest.mark.parametrize("path, value", [
    (("reader", "links"), 1),
    (("reader", "support_copies"), 1),
    (("engine", "links"), -1),
])
def test_a_record_that_does_not_fit_the_files_is_refused(record, path, value):
    stale = copy.deepcopy(record)
    stale[path[0]][path[1]] += value
    with pytest.raises(lt.BuildError):
        lt.build(rec=stale)


# ── what the page has to say ─────────────────────────────────────────────────────────────────────────────────────────

def test_the_page_says_what_the_brief_asks_and_ends_with_the_open_question(page):
    headings = [line for line in page.split("\n") if line.startswith("## ")]
    assert headings[-1] == "## 9. The open question"
    assert "## 8. What this page could not verify" in headings
    last = page[page.index("## 9. The open question"):]
    assert "decision 4 of `ACTION_POINTS.md`" in last and "how should strength and transfer work" in last
    decisions = (REPO / "docs" / "atlas_pln" / "ACTION_POINTS.md").read_text(encoding="utf-8")
    assert "| 4 | **How do strength and transfer work?**" in decisions
    assert "the rules do not tell a trial outcome, a binding fact and a genetic association apart" in page
    assert "(Implication (State A) (Not (State B)))" in page
    for path in ("docs/pettachainer_spike/RESULTS.md", "docs/atlas_pln/TWO_SIDED_RULES.md", "vendor/pln_fork/PROVENANCE.md",
                 "kb/rules/pln_deduction.metta", "kb/rules/epistemic_calibration.metta", "kb/rules/drugage_calibration.metta"):
        assert (REPO / path).is_file(), path
        assert Path(path).name in page, path
    assert "—" not in page and "–" not in page


# ── with the engine ──────────────────────────────────────────────────────────────────────────────────────────────────

@requires_petta
def test_the_committed_record_is_what_the_engine_returns_today():
    assert lt.main(["--record", "--check"]) == 0
