"""Record what the GenAge page is built from: the source records of one gene, the atoms we store for it, the constants
that would give it a confidence, and what the engine and the ranker answer about it today.

    PETTA_HOME=... python -m scripts.atlas.examples.record_genage            # write recorded/genage.json
    PETTA_HOME=... python -m scripts.atlas.examples.record_genage --check    # fail if the committed record is out of date

Needs PeTTa (the queries of section 3 run on it) and build/drugage_etl.metta (the ranker loads it). Nothing is written
outside docs/pln_examples/recorded/: the two GenAge parsers are run into a temporary folder, exactly as
scripts/run_etl.sh runs them into build/, and their output is read from there.

What is recorded, for the gene of `common.GENAGE`:

* `source`: its row of the human table and the rows of the model-organism table that carry the same symbol (letter case
  ignored, the key the service's gene lookup uses), every field as the table has it, and counts over both tables;
* `atoms`: the atoms the parsers write for those rows, each with the file and line it would stand on under build/;
* `calibration`: the `selection-basis-confidence` table with file and line, and every place a `.metta` file of the
  repository root uses that function or one of the GenAge predicates outside its own declaration;
* `lookup`: what the service's gene lookup (`GET /genes/<symbol>`, `ontology.gene_index`) returns;
* `queries`: questions put to the ranker's knowledge base with the gene's GenAge atoms added, and the engine's answers;
* `ranker`: the ranker's run for the drug that acts on the gene (`record.record_case`), with where its links lead;
* `lift`: the model-organism record put through the rule DrugAge rows go through (`ontology.drugage_fold.lift_row`),
  which is what the page's proposal reuses.
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import importlib
import io
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Optional

from .common import GENAGE, GENAGE_RECORD, RECORD_SCHEMA, REPO, dump_json, load_json, read_atom, tokens
from .record import RecordError, Stack, record_case

from core import pln_runner  # noqa: E402

CALIBRATION_FUNCTION = "selection-basis-confidence"
#: the predicates the two parsers write, and the two types their rows are instances of
PREDICATES = ("InvolvesGene", "HasSelectionBasis", "HasLifespanEffect", "LifespanChangePercent")
ROW_TYPES = ("HumanAgingGene", "GeneticExperiment")
MODEL_ROLE = {"Pro-Longevity": "Pos", "Anti-Longevity": "Neg"}


def _table(spec: dict) -> list[dict]:
    """The rows of one GenAge table, read from the committed archive; every value is the text the table has."""
    with zipfile.ZipFile(REPO / spec["archive"]) as z:
        text = z.read(spec["member"]).decode("utf-8-sig")
    return list(csv.DictReader(io.StringIO(text)))


def _parsed(spec: dict) -> list[str]:
    """The lines the parser writes for the table, produced the way scripts/run_etl.sh produces the file under build/."""
    if str(REPO) not in sys.path:
        sys.path.insert(0, str(REPO))
    parser = importlib.import_module(spec["parser"])
    with tempfile.TemporaryDirectory() as tmp:
        source = Path(tmp) / spec["member"]
        with zipfile.ZipFile(REPO / spec["archive"]) as z:
            source.write_bytes(z.read(spec["member"]))
        out = Path(tmp) / Path(spec["etl"]).name
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            parser.generate(str(source), str(out))
        return out.read_text(encoding="utf-8").splitlines()


def _gene_atoms(lines: list[str], symbols: set, etl: str) -> list[dict]:
    """The atoms about the gene: its declaration and names, and every atom of a row that involves it."""
    atoms = [(n, read_atom(line), line.strip()) for n, line in enumerate(lines, start=1)]
    rows = {a[1] for _, a, _ in atoms if a and a[0] == "InvolvesGene" and len(a) == 3 and a[2] in symbols}
    keep = []
    for n, a, text in atoms:
        if a and len(a) >= 2 and isinstance(a[1], str) and (a[1] in rows or a[1] in symbols):
            keep.append({"text": " ".join(text.split()), "file": f"{etl}:{n}"})
    return keep


def _counts(human: list[dict], models: list[dict]) -> dict:
    reasons = [[t.strip() for t in r["why"].split(",") if t.strip()] for r in human]
    model_symbols = {r["symbol"].upper() for r in models}
    by_basis: dict[str, int] = {}
    for rs in reasons:
        for b in rs:
            by_basis[b] = by_basis.get(b, 0) + 1
    organisms: dict[str, int] = {}
    for r in models:
        organisms[r["organism"]] = organisms.get(r["organism"], 0) + 1
    change = "avg lifespan change (max obsv)"
    return {"human_records": len(human),
            "human_with_several_reasons": sum(1 for rs in reasons if len(rs) > 1),
            "human_records_per_reason": dict(sorted(by_basis.items())),
            "human_with_a_model_record_by_symbol": sum(1 for r in human if r["symbol"].upper() in model_symbols),
            "model_records": len(models), "model_organisms": dict(sorted(organisms.items())),
            "model_with_a_role": sum(1 for r in models if r["longevity influence"] in MODEL_ROLE),
            "model_roles": {k: sum(1 for r in models if r["longevity influence"] == k) for k in MODEL_ROLE},
            "model_with_a_size": sum(1 for r in models if r[change].strip()),
            "model_with_a_role_and_a_size": sum(1 for r in models if r["longevity influence"] in MODEL_ROLE and r[change].strip())}


def _calibration(stack: Stack) -> dict:
    table, policy_note = {}, None
    for a in stack.by_head.get("=", ()):
        atom = a["atom"]
        if len(atom) == 3 and isinstance(atom[1], list) and atom[1][:1] == [CALIBRATION_FUNCTION] and len(atom[1]) == 2:
            table[atom[1][1]] = {"value": float(atom[2]), "file": a["file"]}
    if not table:
        raise RecordError(f"the stack defines no ({CALIBRATION_FUNCTION} ...)")
    name = next(iter(table.values()))["file"].rpartition(":")[0]
    first = min(int(v["file"].rpartition(":")[2]) for v in table.values())
    # the comment block above the table states how several reasons combine; it is quoted, never interpreted here
    note_lines = []
    for number in range(first - 1, 0, -1):
        line = stack.lines[name][number - 1].strip()
        if not line or line.startswith("(:"):
            continue                                       # the blank line and the function's type declaration
        if not line.startswith(";;"):
            break
        note_lines.append({"text": line.lstrip(";").strip(), "file": f"{name}:{number}"})
    policy_note = [n for n in reversed(note_lines) if n["text"] and set(n["text"]) != {"-"}]
    # every use of the function or of a GenAge predicate in a .metta file of the repository root, outside a declaration
    uses: dict[str, list] = {s: [] for s in (CALIBRATION_FUNCTION, *PREDICATES)}
    stack_files = {Path(p).name for p in pln_runner.atlas_stack()}
    for path in sorted(pln_runner.ONTOLOGY_DIR.glob("*.metta")):
        for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
            toks = list(tokens(line))
            for symbol in uses:
                if symbol not in toks:
                    continue
                atom = read_atom(line)
                declared = atom is not None and atom[0] in ("=", ":") and (
                    atom[1] == symbol or (isinstance(atom[1], list) and atom[1][:1] == [symbol]))
                if not declared:
                    uses[symbol].append({"file": f"{path.name}:{number}", "in_ranker_stack": path.name in stack_files})
    return {"table": table, "policy_note": policy_note, "uses": uses}


def _stack_genage_atoms(stack: Stack) -> dict:
    """How many atoms of the ranker's stack are GenAge rows or facts about one."""
    out = {p: len(stack.by_head.get(p, ())) for p in PREDICATES if p != "InvolvesGene"}
    out.update({f"InstanceOf {t}": sum(1 for a in stack.by_head.get("InstanceOf", ()) if a["atom"][2:3] == [t]) for t in ROW_TYPES})
    return out


def _queries(gene: str, model_symbols: list[str], node: str, extra: str) -> list[dict]:
    asks = [("The human record's reasons, each with the weight the table gives it",
             f"(match &self (, (InvolvesGene $row {gene}) (HasSelectionBasis $row $b)) "
             f"(Reason $row $b ({CALIBRATION_FUNCTION} $b)))")]
    for m in model_symbols:
        asks.append((f"The model-organism record of {m}: the gene's role and the size of the change",
                     f"(match &self (, (InvolvesGene $row {m}) (HasLifespanEffect $row $e) (LifespanChangePercent $row $p)) "
                     f"(Record $row $e $p))"))
    for name in (gene, *model_symbols, node):
        asks.append((f"Any link with a truth value that starts at {name}",
                     f"(match &self (Effect {name} $to $sign $tv) (Link {name} $to $sign $tv))"))
    asks.append((f"Any link with a truth value that ends at {node}",
                 f"(match &self (Effect $from {node} $sign $tv) (Link $from {node} $sign $tv))"))
    asks.append((f"The pathways {node} belongs to", f"(match &self (GeneInPathway {node} $p) (Member {node} $p))"))
    # on PeTTa, the runtime the ranker itself uses, with the stack's files as the ranker's child loads them
    from core import atlas_ranker as ar
    from core.metta_runtime import get_runtime
    blocks = ar.read_stack(pln_runner.atlas_stack()) + [("genage_slice.metta", extra)]
    results = get_runtime("petta").run_program(ar.engine_text(blocks), [f"!{text}" for _, text in asks])
    if len(results) != len(asks):
        raise RecordError(f"the engine answered {len(results)} of {len(asks)} queries")
    return [{"question": q, "query": f"!{text}", "answers": sorted(" ".join(a.split()) for a in found)}
            for (q, text), found in zip(asks, results)]


def _lift(row: dict, row_id: str) -> Optional[dict]:
    """The model-organism record through the DrugAge row rule, as one row of unreported significance outside the ITP."""
    from ontology import drugage_fold as df
    from ontology.drugage_scoring import load_knobs
    from ontology.drugage_selector import DrugAgeRow
    change = row["avg lifespan change (max obsv)"].strip()
    if not change:
        return None
    knobs = load_knobs(force=True)
    species = row["organism"].replace(" ", "_")
    lifted = df.lift_row(DrugAgeRow(row_id, row["symbol"], species, False, None, float(change), ""), knobs)
    return {"row": row_id, "species": species, "change_percent": float(change), "strength": lifted.strength,
            "confidence": lifted.native_confidence, "tier": lifted.tier_category,
            "tier_confidence": knobs.evidence_confidence[lifted.tier_category], "significance": "Unreported",
            "gate": knobs.sig_gates["Unreported"], "half_saturation": knobs.halfsat}


def record_genage() -> dict:
    gene, node = GENAGE["gene"], f"Gene_{GENAGE['gene']}"
    human, models = _table(GENAGE["human"]), _table(GENAGE["models"])
    mine = [(i, r) for i, r in enumerate(human) if r["symbol"] == gene]
    if len(mine) != 1:
        raise RecordError(f"the human table has {len(mine)} records for {gene}")
    model_rows = [(i, r) for i, r in enumerate(models) if r["symbol"].upper() == gene.upper()]
    if not model_rows:
        raise RecordError(f"the model-organism table has no record with the symbol {gene}")
    model_symbols = sorted({r["symbol"] for _, r in model_rows})

    atoms = {"human": _gene_atoms(_parsed(GENAGE["human"]), {gene}, GENAGE["human"]["etl"]),
             "models": _gene_atoms(_parsed(GENAGE["models"]), set(model_symbols), GENAGE["models"]["etl"])}
    extra = "\n".join(a["text"] for part in ("human", "models") for a in atoms[part])

    from ontology.gene_index import gene_index
    found, resolved_as = gene_index().lookup(gene)
    stack = Stack()
    ranker = record_case("genage", {"compound": GENAGE["compound"], "request": dict(GENAGE["request"])})
    return {
        "schema": RECORD_SCHEMA, "case": "genage", "gene": gene, "node": node,
        "source": {"human": {"archive": GENAGE["human"]["archive"], "member": GENAGE["human"]["member"],
                             "columns": list(human[0]), "row_index": mine[0][0], "record": mine[0][1]},
                   "models": {"archive": GENAGE["models"]["archive"], "member": GENAGE["models"]["member"],
                              "columns": list(models[0]),
                              "records": [{"row_index": i, "record": r} for i, r in model_rows]},
                   "counts": _counts(human, models)},
        "atoms": atoms,
        "parsers": {part: f"{GENAGE[part]['parser']}.py" for part in ("human", "models")},
        "calibration": _calibration(stack),
        "stack": {"files": [Path(p).name for p in pln_runner.atlas_stack()], "genage_atoms": _stack_genage_atoms(stack),
                  "node_atoms": [{"text": a["text"], "file": a["file"]} for head in sorted(stack.by_head)
                                 for a in stack.by_head[head] if node in a["atom"][1:3]]},
        "lookup": {"query": gene, "resolved_as": resolved_as, "sources": sorted({r.source for r in found}),
                   "records": [r.as_dict() for r in found]},
        "queries": _queries(gene, model_symbols, node, extra),
        "ranker": ranker,
        "lift": [x for x in (_lift(r, f"GenAgeModelRow_{i}") for i, r in model_rows) if x],
    }


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--check", action="store_true", help="compare with the committed record; write nothing")
    args = parser.parse_args(argv)
    record = record_genage()
    if args.check:
        stale = not GENAGE_RECORD.is_file() or load_json(GENAGE_RECORD) != record
        print(f"genage: {'out of date' if stale else 'up to date'}")
        return 1 if stale else 0
    dump_json(GENAGE_RECORD, record)
    print(f"wrote {GENAGE_RECORD.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
