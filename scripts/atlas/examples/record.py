"""Record what the worked-example pages are built from: the ranker's answer, its reasoning trace and the stored atoms.

    PETTA_HOME=... python -m scripts.atlas.examples.record            # both cases
    PETTA_HOME=... python -m scripts.atlas.examples.record --check    # fail if a committed record is out of date

This is the one step of the example pack that needs the engine (PeTTa, and the git-ignored build/drugage_etl.metta).
For each case of `common.CASES` it asks the atlas ranker (`core.atlas_ranker.rank`, what `POST /atlas/rank` runs) twice:
for the whole candidate pool, which gives the compound's rank and, through `core.atlas_tv`, its rank under each
truth-value policy; and for the compound alone at trace level 3, which gives its routes, the evidence behind every
link and every rule application the chainer made (`core.pln_trace`). It then copies, from the knowledge-base files, the
atoms those links are stored as, with their source notes and evidence ids, the constants the truth values were built
from, and (for a compound with animal lifespan evidence) its DrugAge rows.

The record holds no time stamp and no path of this machine, so recording twice on one knowledge base writes the same
bytes. `scripts.atlas.examples.build` turns the records into the pages and needs no engine.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any, Optional

from .common import (CASES, DRUGAGE_BUILD, PATHWAYS_SNAPSHOT, RECORD_SCHEMA, RECORDED_DIR, REPO, dump_json, load_json,
                     read_atom, read_atoms, stv_of)

from core import atlas_ranker as ar  # noqa: E402
from core import atlas_tv, pln_runner  # noqa: E402
from core import tv_policy as tvp  # noqa: E402

#: the rule sets shown side by side, in page order (label -> how to build the policy)
POLICIES = (("legacy", {}), ("libpln", {}), ("uptake_v1", {}), ("beta_variance", {"k": 800.0}), ("beta_variance", {"k": 1.0}))
#: nodes a walk from a compound toward a mechanism passes through
_MECHANISM_PREFIXES = ("Gene_", "Pathway_", "Mech_")


class RecordError(RuntimeError):
    """The ranker's answer and the knowledge-base files do not fit together as the pages assume."""


# ── the knowledge-base files, as atoms with their file:line ─────────────────────

class Stack:
    """Every one-line atom of the atlas stack, by head, each with the place it is stored."""

    def __init__(self) -> None:
        self.by_head: dict[str, list[dict]] = {}
        self.lines: dict[str, list[str]] = {}
        for path in pln_runner.full_kb_paths():
            lines = Path(path).read_text(encoding="utf-8").splitlines()
            self.lines[Path(path).name] = lines
            for number, line in enumerate(lines, start=1):
                atom = read_atom(line)
                if atom and isinstance(atom[0], str):
                    self.by_head.setdefault(atom[0], []).append(
                        {"atom": atom, "text": line.strip(), "file": f"{Path(path).name}:{number}"})

    def where(self, head: str, *args: str) -> list[dict]:
        """The atoms with that head whose first arguments are `args`."""
        return [a for a in self.by_head.get(head, ()) if a["atom"][1:1 + len(args)] == list(args)]

    def at(self, place: str) -> str:
        name, _, number = place.rpartition(":")
        return self.lines[name][int(number) - 1].strip()

    def expression_at(self, place: str) -> str:
        """The whole expression that starts on that line (a rule runs over several lines), its lines joined by newlines."""
        name, _, number = place.rpartition(":")
        taken: list[str] = []
        for line in self.lines[name][int(number) - 1:]:
            taken.append(line.rstrip())
            try:
                if read_atoms("\n".join(taken)):
                    return "\n".join(taken)
            except ValueError:
                continue                                   # not closed yet: take the next line
        raise RecordError(f"{place} does not start a complete expression")


def _link_record(stack: Stack, entry: dict) -> dict:
    """The stored form of one link: its atom, its source note and the evidence ids that name it."""
    src, dst = entry["from"], entry["to"]
    out = {"from": src, "to": dst, "file": entry.get("file"), "atom": None,
           "source": [a["text"] for a in stack.where("EffectSource", src, dst)],
           "source_file": [a["file"] for a in stack.where("EffectSource", src, dst)],
           "evidence_ids": [{"text": a["text"], "file": a["file"]} for a in stack.where("EvidenceId", src, dst)]}
    if entry.get("file") and entry.get("kind") == "translation":
        # not a stored link: a rule of the read-out file builds it for the candidate at request time
        out["atom"] = stack.expression_at(entry["file"])
    elif entry.get("file"):
        text = stack.at(entry["file"])
        atom = read_atom(text)
        tv = stv_of(atom) if atom else None
        if atom is None or atom[:4] != ["Effect", src, dst, entry["sign"]] or tv is None or \
                abs(tv[0] - entry["strength"]) > 1e-12 or abs(tv[1] - entry["confidence"]) > 1e-12:
            raise RecordError(f"{entry['file']} does not hold the link {src} -> {dst} the ranker reported: {text!r}")
        out["atom"] = text
    return out


def _mechanism_walk(stack: Stack, compound: str, on_routes: set) -> dict:
    """The links that lead from the compound toward a mechanism (compound -> gene -> pathway -> mechanism -> disease) and
    are on no counted route, followed until they stop, with what the knowledge base says about where they stop."""
    effects = stack.by_head.get("Effect", [])
    links: list[dict] = []
    frontier, seen = [compound], {compound}
    while frontier:
        node = frontier.pop(0)
        for a in effects:
            atom = a["atom"]
            if atom[1] != node or (atom[1], atom[2]) in on_routes:
                continue
            if node == compound and not atom[2].startswith("Gene_"):
                continue                                   # a direct link to another disease is not a mechanism walk
            tv = stv_of(atom)
            if tv is None:
                continue
            entry = {"from": atom[1], "to": atom[2], "sign": atom[3], "strength": tv[0], "confidence": tv[1],
                     "file": a["file"]}
            links.append({**entry, **_link_record(stack, entry)})
            if atom[2] not in seen and atom[2].startswith(_MECHANISM_PREFIXES):
                seen.add(atom[2])
                frontier.append(atom[2])
    reached = {l["to"] for l in links}
    ends = sorted(n for n in reached if not any(l["from"] == n for l in links))
    refused = [r for r in load_json(PATHWAYS_SNAPSHOT).get("refused_links", ()) if r.get("from") in ends]
    membership = [{"text": a["text"], "file": a["file"]} for n in ends for a in stack.where("GeneInPathway", n)]
    return {"links": links, "ends": ends,
            "refused": [{k: r.get(k) for k in ("from", "to", "kind", "reason_short", "reason")} for r in refused],
            "membership": membership}


def _constants(stack: Stack, engine: dict) -> dict:
    tiers = {}
    for a in stack.by_head.get("=", ()):
        atom = a["atom"]
        if len(atom) == 3 and isinstance(atom[1], list) and atom[1][:1] == ["evidence-confidence"] and len(atom[1]) == 2:
            tiers[atom[1][1]] = {"value": float(atom[2]), "file": a["file"]}
    half = stack.where("OutcomeRatioHalfSaturation")
    bridge = [a for a in stack.where("Effect", "Lifespan", "Mortality")]
    from ontology.drugage_scoring import load_knobs
    knobs = load_knobs(force=True)
    return {"tiers": tiers,
            "outcome_ratio_half_saturation": {"value": float(half[0]["atom"][1]), "file": half[0]["file"]} if half else None,
            "lifespan_mortality_bridge": {"text": bridge[0]["text"], "file": bridge[0]["file"]} if bridge else None,
            "hop_discount": engine["discount"], "leak": engine["leak"],
            "drugage": {"lifespan_half_saturation": knobs.halfsat, "significance_gates": dict(knobs.sig_gates),
                        "clade_categories": dict(knobs.clade_categories), "untaxonomised_category": knobs.untaxonomised_category,
                        "chain_discount": knobs.chain_discount}}


def _context(stack: Stack, compound: str, response: dict, nodes: set) -> list[dict]:
    """The non-chaining facts the page quotes: why the compound is a candidate, what makes a biomarker relevant, and how
    a route's end node counts for the requested disease."""
    out: list[dict] = []
    disease = response["disease_symbol"]
    targets = set(response.get("disease_targets") or [disease])
    out += [a for a in stack.by_head.get("CandidateFor", ()) if a["atom"][1:3] == [disease, compound]]
    out += [a for a in stack.by_head.get("CandidateReason", ()) if a["atom"][1:3] == [disease, compound]]
    out += [a for a in stack.by_head.get("Approved", ()) if a["atom"][1] == compound and a["atom"][2] in targets]
    for a in stack.by_head.get("DisplayName", ()):
        if a["atom"][1] == compound:
            out.append(a)
    for a in stack.by_head.get("BiomarkerRelevance", ()) + stack.by_head.get("BiomarkerName", ()):
        if a["atom"][1] in nodes:
            out.append(a)
    for a in stack.by_head.get("Inheritance", ()):
        if a["atom"][1] in nodes and a["atom"][2] in targets:
            out.append(a)
    rows = {(r["pc_group"], r["window"], r["condition"]) for r in response["relevance"].get("biomarkers", ())
            if r["biomarker"] in nodes}
    rows |= {(r["pc_group"], r["window"], r["disease"]) for r in response["relevance"].get("cause_of_death", ())}
    for head in ("PCAssociatedDisease", "PCCauseOfDeath"):
        out += [a for a in stack.by_head.get(head, ()) if tuple(a["atom"][1:4]) in rows]
    return [{"text": a["text"], "file": a["file"]} for a in out]


# ── DrugAge ─────────────────────────────────────────────────────────────────────

def _drugage_rows(compound: str) -> list[dict]:
    """The compound's rows of the DrugAge build, each with its atoms as stored and the fields the fold reads."""
    from ontology import drugage_fold as df
    from ontology.drugage_scoring import load_knobs
    from ontology.drugage_selector import load_rows
    knobs = load_knobs(force=True)
    rows = []
    for r in load_rows(DRUGAGE_BUILD):
        if r.compound != compound:
            continue
        lifted = df.lift_row(r, knobs)
        facts: dict[str, Any] = {}
        atoms = []
        for line in r.block.splitlines():
            atom = read_atom(line)
            if not atom:
                continue
            atoms.append(line.strip())
            head, value = atom[0], atom[2] if len(atom) > 2 else True
            facts[head] = [x if isinstance(x, str) else " ".join(map(str, x)) for x in value] if isinstance(value, list) else value
        rows.append({"row": r.row_id, "paper": r.pmid, "species": r.species, "itp": r.is_itp, "sex": r.sex,
                     "change_percent": r.avg_change, "significance": r.significance,
                     "strain": facts.get("UsesStrain"), "dose": facts.get("Concentration"),
                     "age_at_start": facts.get("AgeAtInitiation"), "atoms": atoms,
                     #: the row's own truth value as the fold lifts it (None when the row reports no change)
                     "tier": lifted.tier_category if lifted else None,
                     "strength": lifted.strength if lifted else None,
                     "confidence": lifted.native_confidence if lifted else None})
    return rows


def _fold(compound: str, pooled: dict) -> dict:
    """The paper-level fold of the compound's rows, member by member, as `drugage_fold` computes it; checked against the
    pooled link the ranker chained (`pooled`: that link's evidence entry)."""
    from ontology import drugage_fold as df
    from ontology.drugage_scoring import load_knobs
    from ontology.drugage_selector import load_rows
    knobs = load_knobs(force=True)
    rows = [r for r in load_rows(DRUGAGE_BUILD) if r.compound == compound]
    fold = df.fold_compound(rows, knobs=knobs)
    items = []
    for it in fold.items:
        members = []
        for m in it.members:
            tier = knobs.evidence_confidence[m.tier_category]
            members.append({"paper": m.unit, "row": m.row.row_id, "rows_of_paper": sum(1 for r in rows if df.evidence_unit_of(r) == m.unit),
                            "species": m.row.species, "itp": m.row.is_itp, "change_percent": m.row.avg_change,
                            "significance": m.row.significance, "tier": m.tier_category, "tier_confidence": tier,
                            "gate": 1.0 if m.row.is_itp else knobs.sig_gates.get(m.row.significance or "Unreported", 0.6),
                            "strength": m.strength, "confidence": m.native_confidence})
        items.append({"sign": it.sign, "strength": it.strength, "confidence": it.native_confidence,
                      "confidence_discounted": it.confidence, "papers": list(it.units), "rows_covered": it.rows_covered,
                      "members": members})
    protective = next((i for i in items if i["sign"] == df.SIGN_NEG), None)
    if protective is None or abs(protective["strength"] - pooled["strength"]) > 1e-12 \
            or abs(protective["confidence"] - pooled["confidence"]) > 1e-12 or protective["papers"] != pooled["papers"]:
        raise RecordError(f"the fold of {compound}'s rows is not the pooled link the ranker chained")
    net = fold.net
    return {"rows": fold.rows_total, "rows_with_a_change": fold.rows_scorable, "papers": fold.units, "items": items,
            "zero_rows": df.DEFAULT_ZERO_ROWS, "confidence_cap": df.CONFIDENCE_CAP,
            "net": None if net is None else {"score": net.score, "sign": net.sign, "strength": net.strength,
                                             "confidence": net.confidence}}


def _fold_variants(compound: str, scopes: dict) -> list[dict]:
    """The compound's rows folded once per scope (all species, one species) and per convention for a row that reports a
    change of exactly zero, with each side's members, so a page can show what the bookkeeping alone changes."""
    from ontology import drugage_fold as df
    from ontology.drugage_scoring import load_knobs
    from ontology.drugage_selector import load_rows
    knobs = load_knobs(force=True)
    every = [r for r in load_rows(DRUGAGE_BUILD) if r.compound == compound]
    out = []
    for scope, species in scopes.items():
        rows = [r for r in every if species is None or r.species == species]
        changes = [r.avg_change for r in rows if r.avg_change is not None]
        for convention in df.ZERO_ROW_CONVENTIONS:
            fold = df.fold_compound(rows, knobs=knobs, zero_rows=convention)
            net = fold.net
            sides = []
            for it in fold.items:
                sides.append({"sign": it.sign, "strength": it.strength, "confidence": it.native_confidence,
                              "confidence_discounted": it.confidence, "rows_covered": it.rows_covered,
                              "members": [{"paper": m.unit, "row": m.row.row_id, "species": m.row.species, "itp": m.row.is_itp,
                                           "change_percent": m.row.avg_change, "significance": m.row.significance,
                                           "tier": m.tier_category, "strength": m.strength, "confidence": m.native_confidence}
                                          for m in it.members]})
            out.append({"scope": scope, "species": species, "zero_rows": convention, "default": convention == df.DEFAULT_ZERO_ROWS,
                        "rows": fold.rows_total, "rows_with_a_change": fold.rows_scorable, "papers": fold.units,
                        "species_count": len({r.species for r in rows}),
                        "rows_up": sum(1 for c in changes if c > 0), "rows_down": sum(1 for c in changes if c < 0),
                        "rows_zero": sum(1 for c in changes if c == 0), "sides": sides,
                        "net": None if net is None else {"score": net.score, "sign": net.sign, "strength": net.strength,
                                                         "confidence": net.confidence, "direction": net.direction,
                                                         "papers_protective": net.papers_neg, "papers_harmful": net.papers_pos}})
    return out


# ── one case ────────────────────────────────────────────────────────────────────

def _policy(name: str, params: dict, engine: dict) -> tvp.Policy:
    return atlas_tv.request_policy(name, params.get("k"), leak=engine.get("leak"), hop_discount=engine.get("discount"))


def record_case(name: str, spec: Optional[dict] = None) -> dict:
    """The record of one case of `CASES`, or of `spec` (a compound and a request) under that name."""
    spec = spec or CASES[name]
    compound, request = spec["compound"], dict(spec["request"])
    pool = ar.rank({**request, "trace_level": 0})
    alone = ar.rank({**request, "candidates": [compound], "trace_level": 3})
    in_pool = next((it for it in pool["items"] if it["name"] == compound), None)
    item = next((it for it in alone["items"] if it["name"] == compound), None)
    if in_pool is None or item is None:
        raise RecordError(f"{compound} is not a scored candidate of this request")
    if abs(in_pool["score"] - item["score"]) > 1e-12:
        raise RecordError(f"{compound} scores {in_pool['score']} in the pool and {item['score']} alone")
    engine = alone["engine"]
    stack = Stack()

    routes = list(item["routes"]) + list((item.get("animal_lifespan") or {}).get("routes") or ())
    on_routes = {(e["from"], e["to"]) for r in routes for e in r["evidence"]}
    links: dict[str, dict] = {}
    for r in routes:
        for e in r["evidence"]:
            links.setdefault(f"{e['from']}>{e['to']}", _link_record(stack, e))
    nodes = {n for r in routes for n in r["nodes"]}

    ranks = []
    sections = [it["section"] for it in pool["items"]]
    kinds = {it["name"]: list(it.get("evidence_kinds") or ()) for it in pool["items"]}
    route_kinds: dict[str, int] = {}
    for it in pool["items"]:
        for r in it["routes"]:
            route_kinds[r["kind"]] = route_kinds.get(r["kind"], 0) + 1
    for pname, params in POLICIES:
        policy = _policy(pname, params, engine)
        block = atlas_tv.revalue_response(pool, policy)
        if block["errors"]:
            raise RecordError(f"{policy.label} could not value the pool: {block['errors'][:2]}")
        mine = block["items"][compound]
        above = block["order"][:block["order"].index(compound)]
        ranks.append({"policy": policy.label, "name": pname, "k": policy.k, "score": mine["score"], "rank": mine["rank"],
                      "section_rank": mine["section_rank"], "score_range": mine.get("score_range"),
                      "first": block["order"][0], "kendall_tau": block["comparison"]["kendall_tau"],
                      #: who ranks above the compound under this rule set (the first 12), and on what kind of evidence
                      "above": [{"name": n, "score": block["items"][n]["score"], "evidence_kinds": kinds[n]}
                                for n in above[:12]]})

    keep = {k: v for k, v in item.items() if k != "explanation"}
    keep["rank"], keep["section_rank"] = in_pool["rank"], in_pool["section_rank"]
    record = {
        "schema": RECORD_SCHEMA, "case": name, "compound": compound, "request": request,
        "response": {k: alone[k] for k in ("disease", "disease_symbol", "disease_targets", "sex", "pc_groups", "risk_window",
                                           "windows", "relevance", "relevant_biomarkers", "relevant_mechanisms")},
        "engine": {k: engine.get(k) for k in ("runtime", "chainer", "ranker", "chain_confidence", "discount", "leak", "mapping",
                                              "ruleset", "kb_version", "kb_files", "drugage_source", "drugage_rows",
                                              "complete", "mortality_in_score", "translation")},
        "pool": {"size": len(pool["items"]), "in_section": sections.count(in_pool["section"]),
                 "not_scored": len(pool.get("not_scored") or ()), "route_kinds": route_kinds,
                 "with_animal_lifespan_in_score": sum(1 for it in pool["items"]
                                                      if (it.get("animal_lifespan") or {}).get("in_score")),
                 "top": [{"name": it["name"], "score": it["score"], "section": it["section"]} for it in pool["items"][:3]]},
        "policy_ranks": ranks,
        "parity": atlas_tv.legacy_parity(pool)["max_abs_difference"],
        "item": keep,
        "links": links,
        "mechanism_walk": _mechanism_walk(stack, compound, on_routes),
        "context": _context(stack, compound, alone, nodes),
        "constants": _constants(stack, engine),
        "drugage_rows": _drugage_rows(compound) if item.get("animal_lifespan") else [],
        "fold": None,
    }
    animal = (item.get("animal_lifespan") or {}).get("routes") or ()
    if animal:
        # a compound with rows in both directions has two animal routes; the fold is checked against the protective one
        protective = next((r for r in animal if r["sign"] == "Neg"), animal[0])
        record["fold"] = _fold(compound, protective["evidence"][0])
    if spec.get("fold_scopes"):
        record["fold_variants"] = _fold_variants(compound, spec["fold_scopes"])
    return record


def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("cases", nargs="*", default=sorted(CASES), help="the cases to record (default: all)")
    parser.add_argument("--check", action="store_true", help="compare with the committed records; write nothing")
    args = parser.parse_args(argv)
    stale = []
    for name in args.cases:
        record = record_case(name)
        path = RECORDED_DIR / f"{name}.json"
        if args.check:
            if not path.is_file() or load_json(path) != record:
                stale.append(name)
            print(f"{name}: {'out of date' if name in stale else 'up to date'}")
        else:
            dump_json(path, record)
            print(f"wrote {path.relative_to(REPO)}")
    return 1 if stale else 0


if __name__ == "__main__":
    sys.exit(main())
