"""Build docs/atlas_pln/LINK_TYPES.md: which link types the Atlas knowledge base stores, and what the chainer reasons on.

    python -m scripts.atlas.link_types                    write the page from the committed files and the record
    python -m scripts.atlas.link_types --check            write nothing; exit 1 if the page on disk differs
    python -m scripts.atlas.link_types --record           run the engine and write the record (needs PeTTa and build/)
    python -m scripts.atlas.link_types --record --check   run the engine; exit 1 if the committed record differs

Where each number on the page comes from:

* the stored links and facts (the counts, signs, strengths, tiers and the example atoms): read here from the committed
  `.metta` files, form by form with the repository's own reader, every time the page is built;
* what the chainer was given and what it derived: docs/atlas_pln/link_types_record.json, written by `--record` from one
  traced request to `core.atlas_ranker.rank_atlas_outcome` (cardiovascular disease, male, PC1M, trace level 2) and one
  more load of the same knowledge base in which the chainer's own reader (`core.pln_chainer.collect_links`) lists the
  links and derives one mechanism chain;
* the library's rules and formulas: quoted from vendor/pln_fork/lib_pln_restricted.metta as the file has them.

The build refuses to write a page when the record and the files disagree (a stored `Effect` count that is not the
chainer's, an example atom that moved), so a stale record cannot produce a page that looks current. The same inputs give
the same bytes: nothing here reads a clock or the network, and the record holds no path of the machine it was made on.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional

REPO = Path(__file__).resolve().parents[2]
for _p in (str(REPO), str(REPO / "pln_chat")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core import pln_chainer as pc  # noqa: E402
from core import pln_runner  # noqa: E402
from core.metta_runtime import split_top_level_forms  # noqa: E402
from kb_layout import curated_metta_paths  # noqa: E402

PAGE = REPO / "docs" / "atlas_pln" / "LINK_TYPES.md"
RECORD = REPO / "docs" / "atlas_pln" / "link_types_record.json"
RECORD_SCHEMA = "atlas-link-types-record/1"
LIBRARY = REPO / "vendor" / "pln_fork" / "lib_pln_restricted.metta"
LIBRARY_FULL = REPO / "vendor" / "pln_fork" / "lib_pln_fork.metta"

#: the one request the record is made from
REQUEST = {"disease": "CardiovascularDisease", "sex": "M", "pc_groups": ["PC1M"]}
TRACE_LEVEL = 2

#: the files the Atlas ranker was built on (the six data files and the read-out rule)
ATLAS_FILES: tuple[str, ...] = tuple(pln_runner.ATLAS_DATA_FILES) + (pln_runner.ATLAS_RANKING_FILE,)
#: loaded with every request and queried only when the request carries a patient block
SAFETY_FILES: tuple[str, ...] = (pln_runner.ATLAS_SAFETY_FACTS_FILE, pln_runner.ATLAS_SAFETY_RULES_FILE)

#: how a node name is given a kind (the knowledge base has no single place that says it; these are its naming rules)
PREFIX_KINDS = (("Gene_", "Gene"), ("Pathway_", "Pathway"), ("Mech_", "Mechanism"), ("Biomarker_", "Biomarker"))
OUTCOME_NODES = ("AnimalLifespan", "Lifespan", "Mortality")

#: the stored from-to kinds, in the order of a route, with what the builders say about each. The sentences are written
#: here; the counts beside them are not.
KINDS: tuple[dict, ...] = (
    {"key": ("Compound", "Gene"), "name": "compound to gene",
     "what": "a drug acts on a protein target",
     "sign": ("ChEMBL's action type for the drug and target: inhibitor, antagonist, blocker or negative modulator gives "
              "`Neg`; agonist, activator, positive modulator or opener gives `Pos`; any other action type gives no link"),
     "strength": "a constant: 0.9 when ChEMBL calls the interaction direct, 0.7 when indirect",
     "confidence": ("the tier of the drug's highest clinical phase in ChEMBL (phase 4: `MultipleHumanTrials`), not of any "
                    "binding measurement")},
    {"key": ("Gene", "Pathway"), "name": "gene to pathway",
     "what": "a protein drives or restrains a pathway",
     "sign": ("the gene's role as its UniProt function text states it (the sentence is quoted in the data snapshot); "
              "membership of a pathway alone gives a `GeneInPathway` fact and no link"),
     "strength": "a constant, 0.8",
     "confidence": "one tier for all, `AnimalStudies_Replicated`, standing for mechanistic consensus"},
    {"key": ("Pathway", "Mechanism"), "name": "pathway to mechanism",
     "what": "more activity of a pathway worsens or protects against an ageing mechanism",
     "sign": "a cited review that states the direction; a mixed or context-dependent direction gives no link",
     "strength": "the floor 0.5: a direction with no size",
     "confidence": "`MechanisticReview`"},
    {"key": ("Mechanism", "Disease"), "name": "mechanism to disease",
     "what": "an ageing mechanism raises a disease",
     "sign": ("a cited human study (a meta-analysis of cohorts, one cohort, one randomized trial) or a review; the "
              "LinAge2 table listing the two together is not taken as a sign"),
     "strength": ("the hazard-ratio rule on a per-unit hazard ratio or relative risk where the source gives one, else "
                  "the floor 0.5"),
     "confidence": "by the kind of source: cohorts `Epidemiological`, one trial `SingleHumanTrial`, a review "
                   "`MechanisticReview`"},
    {"key": ("Compound", "Disease"), "name": "compound to disease",
     "what": "a drug lowers or raises a disease outcome in people",
     "sign": ("an approved indication gives `Neg`; a human study gives `Neg` for a protective result and `Pos` for a "
              "harmful one; a study that found no effect gives a `HumanNull` fact and no link"),
     "strength": ("s = x / (x + k), where x is the absolute value of the logarithm of the trial's primary-endpoint hazard "
                  "ratio or relative risk and k is the median x of the approved cardiovascular drugs; the floor 0.5 when "
                  "no usable ratio exists"),
     "confidence": ("`MultipleHumanTrials` for an approved indication whatever the grading trial's design; a study of an "
                    "unapproved use takes its design's tier")},
    {"key": ("Compound", "Biomarker"), "name": "compound to biomarker",
     "what": "a drug lowers or raises a measured quantity",
     "sign": "a randomized trial or a meta-analysis of trials stating that the drug lowers (`Neg`) or raises (`Pos`) it",
     "strength": "the floor 0.5: the size of the change is kept in the source note, not in the truth value",
     "confidence": "by design: one trial `SingleHumanTrial`, a meta-analysis or two trials `MultipleHumanTrials`"},
    {"key": ("Biomarker", "Disease"), "name": "biomarker to disease",
     "what": "a higher level of a measured quantity causes more or less of a disease",
     "sign": ("human genetic evidence (Mendelian randomization) that a higher level raises (`Pos`) or lowers (`Neg`) the "
              "disease; never a pool of drug trials"),
     "strength": "the floor 0.5: direction only; the per-unit estimate is kept in the source note",
     "confidence": "one tier for all, `MendelianRandomization`"},
)
KIND_BY_KEY = {k["key"]: k for k in KINDS}

#: one real link per stored kind, by its two nodes. The first three lie on one counted route of the traced request; the
#: other four form one chain the chainer is asked to derive in the record's second load.
EXAMPLES: tuple[tuple[str, str], ...] = (
    ("Rosuvastatin", "CardiovascularDisease"),
    ("Rosuvastatin", "Biomarker_LDLCholesterol"),
    ("Biomarker_LDLCholesterol", "AcuteMyocardialInfarction"),
    ("Adalimumab", "Gene_TNF"),
    ("Gene_TNF", "Pathway_NFKBSignaling"),
    ("Pathway_NFKBSignaling", "Mech_Inflammation"),
    ("Mech_Inflammation", "CardiovascularDisease"),
)
#: the two-link route of the traced request the page walks through, and the route that shows the request-time links
WALK_ITEM, WALK_PATH = "Rosuvastatin", ("Rosuvastatin", "Biomarker_LDLCholesterol", "AcuteMyocardialInfarction")
ANIMAL_ITEM = "Rapamycin"
#: the mechanism chain of the second load: a compound that is in no cardiovascular pool, so no request counts this chain
CHAIN_SOURCE, CHAIN_TARGET = "Adalimumab", "CardiovascularDisease"

#: every fact head of the Atlas files that carries no truth value: who reads it during a request, and what for. The build
#: fails on a head that is in the files and not here, so the page cannot leave one out. reader: engine (a query of the
#: ranker or of atlas_ranking.metta matches it), python (request-time Python reads it from the file text), none (written
#: for the builders, the evaluation scripts or a human reader; no request reads it).
FACTS: dict[str, tuple[str, str]] = {
    "CandidateFor": ("engine", "the candidate pool of a disease: the compounds a request for it ranks"),
    "Approved": ("engine", "the compound has a labelled indication for the disease; puts the item in the "
                           "\"treatment\" section; the score does not read it"),
    "HumanNull": ("engine", "a human outcome study that found no effect; becomes a truth value at request time "
                            "(see below)"),
    "EvidenceId": ("engine", "the study a link rests on; two links with the same id count as one piece of evidence "
                             "when routes are revised"),
    "DiseaseLabel": ("engine", "the name the calling service sends for a disease, mapped to the symbol"),
    "DiseaseText": ("engine", "the LinAge2 table's own wording for a disease; a second way to resolve a name"),
    "DisplayName": ("engine", "the human name of a compound whose symbol is not its name"),
    "Inheritance": ("engine", "disease subtype: a route that ends at a subtype counts for the parent (see below)"),
    "PCGroupWindow": ("engine", "a row of the LinAge2 table exists: a PC group in a risk window"),
    "PCAssociatedDisease": ("engine", "the row lists the disease; makes a biomarker relevant when the disease is the "
                                      "condition the biomarker defines"),
    "PCMechanism": ("engine", "the row lists the ageing mechanism; a route through that mechanism then counts"),
    "PCCauseOfDeath": ("engine", "the row lists the disease as a cause of death; lets animal lifespan evidence into "
                                 "the score"),
    "PCRecommends": ("engine", "the row's lifestyle advice; returned with the answer, not scored"),
    "PCScreening": ("engine", "the row's screening advice; returned, not scored"),
    "PCPreventiveCare": ("engine", "the row's preventive-care advice; returned, not scored"),
    "BiomarkerRelevance": ("engine", "the condition a biomarker defines (LDL cholesterol: hypercholesterolaemia); "
                                     "decides whether a route through the biomarker counts for a request"),
    "EffectSource": ("python", "the provenance of one `Effect`: kind of source, reference, evidence tier; shown with "
                               "each route, and compared with the link's confidence"),
    "CandidateExcluded": ("python", "a compound a source lists for the disease and the approval rule refused, with "
                                    "the reason; read when a caller asks about a compound by name"),
    "OutcomeRatioHalfSaturation": ("python", "the constant k of the compound-to-disease strength rule; read when "
                                             "evidence for a compound the files do not hold is built during a request"),
    "ApprovedSource": ("none", "where a curated approval was read (a drug label)"),
    "CandidateReason": ("none", "why a compound is in a pool"),
    "CandidateUnlinked": ("none", "a candidate for which no link could be built"),
    "MechanismNotLinked": ("none", "a drug-target action that gave no link (an action type with no direction)"),
    "GeneInPathway": ("none", "a gene is a member of a pathway, with no direction; no link and no route"),
    "GeneInPathwaySource": ("none", "where a pathway membership was read"),
    "MechanismPathway": ("none", "the calling service's table of mechanisms and pathways, with its rating; the "
                                 "evaluation baseline reads it"),
    "BiomarkerName": ("none", "a biomarker's human name"),
    "BiomarkerRelevanceSource": ("none", "the definition a `BiomarkerRelevance` rests on"),
    "PCGroupSex": ("none", "the sex of a PC group"),
    "PCAssociatedFactor": ("none", "a risk factor the row lists"),
    "ComplicationOf": ("none", "one disease is a complication of another"),
    "PathwayGO": ("none", "a pathway's Gene Ontology id"),
    "PathwayReactome": ("none", "a pathway's Reactome id"),
    "PathwayText": ("none", "the source wording of a pathway"),
    "MechanismText": ("none", "the source wording of a mechanism"),
    "FactorText": ("none", "the source wording of a risk factor"),
    "LifestyleText": ("none", "the source wording of a lifestyle item"),
    "ScreeningText": ("none", "the source wording of a screening item"),
    "PreventiveText": ("none", "the source wording of a preventive-care item"),
}
READER_WORDS = {"engine": "Matched by a query of the ranker in the loaded knowledge base",
                "python": "Read by Python from the file text during a request",
                "none": "Read by no request (kept for the builders, the evaluation scripts and people)"}
#: the rules the restricted library leaves out, as its generated header names them (the build checks each name is there)
DROPPED_RULES = ("Deduction", "Induction", "Abduction", "both Inversions", "Equivalence", "Transitive Similarity",
                 "Evaluation-Implication", "Member-Deduction", "Symmetric Modus Ponens")
DROPPED_LAST = "the three Evaluation-with-Inheritance rules"


class BuildError(RuntimeError):
    """An input the page needs is missing, or the record and the files do not say the same thing."""


# ── reading the knowledge base ──────────────────────────────────────────────────

def _lists(tree: Any) -> Any:
    return [_lists(x) for x in tree] if isinstance(tree, tuple) else tree


def read_forms(text: str) -> list[tuple[int, list]]:
    """(line, expression as nested lists) of every top-level form of a `.metta` text, comments and strings respected
    (`core.metta_runtime.split_top_level_forms`, the reader the runtime itself splits a file with)."""
    out: list[tuple[int, list]] = []
    line, at = 1, 0
    for start, end in split_top_level_forms(text):
        line += text.count("\n", at, start)
        at = start
        if text[start] == "!":
            continue
        try:
            tree = pc.parse_sexpr(text[start:end])
        except pc.PlnChainerError:
            continue
        if isinstance(tree, tuple) and tree and isinstance(tree[0], str):
            out.append((line, _lists(tree)))
    return out


def _stv(atom: list) -> Optional[tuple[str, str]]:
    """The strength and confidence of an Effect atom as the file writes them, or None when they are not two numbers."""
    tv = atom[4] if len(atom) == 5 else None
    if isinstance(tv, list) and len(tv) == 3 and tv[0] == "stv" and all(isinstance(x, str) for x in tv[1:]):
        try:
            float(tv[1]), float(tv[2])
        except ValueError:
            return None
        return tv[1], tv[2]
    return None


class Stored:
    """The committed knowledge base as the page needs it: every form of every file, by file."""

    def __init__(self) -> None:
        self.paths = {p.name: p for p in curated_metta_paths(REPO)}
        missing = [f for f in ATLAS_FILES if f not in self.paths]
        if missing:
            raise BuildError(f"the Atlas files are not all here: missing {', '.join(missing)}")
        self.lines = {name: p.read_text(encoding="utf-8").split("\n") for name, p in self.paths.items()}
        self.forms = {name: read_forms("\n".join(self.lines[name])) for name in self.paths}
        self.candidates: set[str] = set()
        self.diseases: set[str] = set()
        self.pools: dict[str, set[str]] = {}
        self.parents: dict[str, set[str]] = {}
        for name in ATLAS_FILES:
            for _, a in self.forms[name]:
                if a[0] == "CandidateFor" and len(a) == 3:
                    self.candidates.add(a[2])
                    self.diseases.add(a[1])
                    self.pools.setdefault(a[1], set()).add(a[2])
                elif a[0] == ":" and len(a) == 3 and a[2] == "Disease":
                    self.diseases.add(a[1])
        for _, a in self.forms["atlas_linage2_pc.metta"]:
            if a[0] == "Inheritance" and len(a) == 3:
                self.parents.setdefault(a[1], set()).add(a[2])

    def kind(self, node: Any) -> str:
        if not isinstance(node, str):
            return "Other"
        for prefix, kind in PREFIX_KINDS:
            if node.startswith(prefix):
                return kind
        if node in OUTCOME_NODES:
            return node
        if node in self.diseases:
            return "Disease"
        if node in self.candidates:
            return "Compound"
        return "Other"

    def effects(self, files: Any) -> list[dict]:
        """Every Effect atom of `files`, with where it is stored and what its source note says."""
        out = []
        for name in files:
            at_line = dict(self.forms[name])
            for line, a in self.forms[name]:
                if a[0] != "Effect" or len(a) != 5:
                    continue
                # the contract puts a link's source note on the line after it
                note = at_line.get(line + 1)
                if not (note and note[0] == "EffectSource" and len(note) == 6 and note[1:3] == a[1:3]):
                    note = None
                out.append({"from": a[1], "to": a[2], "sign": a[3], "tv": _stv(a), "file": name, "line": line,
                            "atom": json.dumps(a), "text": self.lines[name][line - 1].strip(),
                            "kind": (self.kind(a[1]), self.kind(a[2])),
                            "source": (note[3], note[5]) if note else None,
                            "reference": note[4].strip('"') if note else None})
        return out

    def targets(self, disease: str) -> set[str]:
        """The disease and its subtypes by Inheritance, four levels down, as `atlas-disease-target` reads them."""
        found, frontier = {disease}, {disease}
        for _ in range(4):
            frontier = {child for child, ps in self.parents.items() if ps & frontier} - found
            found |= frontier
        return found

    def find_effect(self, files: Any, src: str, dst: str) -> dict:
        hits = [e for e in self.effects(files) if e["from"] == src and e["to"] == dst]
        if len(hits) != 1:
            raise BuildError(f"expected one stored Effect {src} -> {dst}, found {len(hits)}")
        return hits[0]

    def evidence_ids(self, src: str, dst: str) -> list[str]:
        found = [a[3].strip('"') for name in ATLAS_FILES for _, a in self.forms[name]
                 if a[0] == "EvidenceId" and len(a) == 4 and a[1] == src and a[2] == dst]
        return list(dict.fromkeys(found))

    def tiers(self) -> dict[str, float]:
        """The tier table: evidence category -> confidence, as `kb/rules/epistemic_calibration.metta` defines it."""
        from core.metta_runtime import read_tier_table
        text = "\n".join(self.lines["epistemic_calibration.metta"])
        return {k: float(v) for k, v in read_tier_table(text).items()}


def complete_chains(stored: Stored, effects: list[dict]) -> dict:
    """How many compounds have a signed chain compound -> gene -> pathway -> mechanism -> disease, and for how many the
    chain ends at a disease (or a subtype of one) whose candidate pool holds the compound: the only chains a request can
    count as a route through a mechanism."""
    out_by: dict[str, list[dict]] = {}
    for e in effects:
        out_by.setdefault(e["from"], []).append(e)
    pairs: set[tuple[str, str]] = set()
    for e1 in effects:
        if e1["kind"] != ("Compound", "Gene"):
            continue
        for e2 in out_by.get(e1["to"], ()):
            if e2["kind"] != ("Gene", "Pathway"):
                continue
            for e3 in out_by.get(e2["to"], ()):
                if e3["kind"] != ("Pathway", "Mechanism"):
                    continue
                for e4 in out_by.get(e3["to"], ()):
                    if e4["kind"] == ("Mechanism", "Disease"):
                        pairs.add((e1["from"], e4["to"]))
    usable: set[tuple[str, str]] = set()
    for disease in sorted(stored.diseases):
        reach = stored.targets(disease)
        pool = set().union(*(stored.pools.get(t, set()) for t in reach))
        usable |= {(c, d) for c, d in pairs if d in reach and c in pool}
    return {"compounds": len({c for c, _ in pairs}), "pairs": len(pairs),
            "usable_compounds": len({c for c, _ in usable}), "usable_pairs": len(usable),
            "usable": sorted(f"{c} -> {d}" for c, d in usable)}


# ── the record (the one step that needs the engine) ─────────────────────────────

class RecordError(RuntimeError):
    """The engine's answer does not fit what the page assumes."""


class _ReaderStep:
    """Runs in the PeTTa child after the knowledge base is loaded, like `atlas_ranker.AtlasStep`: lists the links with
    the chainer's own reader, and derives one mechanism chain with the chainer's own functions."""

    def __init__(self, blocks: Any, settings: Any, relevant: list, targets: list) -> None:
        self.blocks = tuple(blocks)
        self.settings = settings
        self.relevant = list(relevant)
        self.targets = list(targets)
        self.result: Optional[dict] = None

    def __call__(self, engine: Any) -> dict:
        from core import atlas_ranker as ar
        from core import pln_trace
        st = self.settings
        ev = lambda expr: [str(x) for x in engine.run("!" + expr)]  # noqa: E731
        links, skipped, nodes = pc.collect_links(ev, self.blocks, caller_blocks=(), fold=None,
                                                 drugage_fold=st.drugage_fold, zero_rows=st.drugage_zero_rows)
        claims = len(links)
        # one stored claim that two citations support gets a second link with its own evidence id, as in the ranker
        sources, _ = ar.effect_sources(self.blocks)
        ar._attach_support(links, self.blocks, sources)
        leak = pc.probe_library(ev)
        discount = pc.read_discount(ev)
        enc = pc._Encoding(links, leak, st.mapping)       # the sentences exactly as a derivation hands them to the library
        wanted = set(EXAMPLES) | {("Lifespan", "Mortality")}
        sentences = {}
        for link in links:
            if (link.src, link.dst) in wanted and link.kind == "curated":
                sentences[f"{link.src} -> {link.dst}"] = {
                    "id": link.id, "as_sent": enc.sentence[link.id],
                    "opaque": {"from": enc.opaque[link.src], "to": enc.opaque[link.dst]},
                    "strength": link.strength, "confidence": link.confidence, "q": enc.q(link), "sign": link.sign}
        # the sub-graph the ranker would hand the library for this compound on this request, were it in the pool
        sub = ar.prune_links(links, CHAIN_SOURCE, self.relevant, self.targets)
        plan = pc.plan_sources(sub, st, [CHAIN_SOURCE], budget_s=pc.request_budget_s())
        table = pc.compute_table(ev, sub, leak=leak, discount=discount, settings=st, sources=[CHAIN_SOURCE], nodes=nodes,
                                 plans=plan)
        routes = [{"path": list(r.path), "sign": r.sign, "strength": r.strength, "confidence": r.confidence,
                   "native_confidence": r.native_confidence, "hops": r.hops, "stamp": list(r.stamp), "end": r.end}
                  for r in table.routes.get(CHAIN_SOURCE, ())]
        calls = [{"source": CHAIN_SOURCE, "target": CHAIN_TARGET, "answered": True, "expressions": set()}]
        trace = pln_trace.limit_trace(pln_trace.build_trace(table, calls, lambda exprs: [ev(e) for e in exprs]), TRACE_LEVEL)
        out = {"links": [[l.src, l.dst, l.sign, l.strength, l.confidence, l.kind, bool(l.terminal)] for l in links],
               "skipped": len(skipped), "support_copies": len(links) - claims, "leak": leak, "discount": discount, "sentences": sentences,
               "chain": {"links": [[l.src, l.dst] for l in sub], "routes": routes, "trace": trace}}
        return json.loads(json.dumps(out, default=str))

    def receive(self, stats: dict) -> None:
        self.result = stats.get("chain")


def _conclusion(trace: dict, path: Any) -> dict:
    for c in (trace or {}).get("conclusions", ()):
        if tuple(c.get("path", ())) == tuple(path):
            return c
    raise RecordError(f"the trace holds no conclusion along {' -> '.join(path)}")


def _trim_conclusion(c: dict) -> dict:
    return {k: c[k] for k in ("path", "sign", "strength", "confidence", "evidence_ids", "readout", "steps")}


def _trim_route(r: dict) -> dict:
    return {k: r.get(k) for k in ("nodes", "sign", "strength", "confidence", "kind", "hops", "stamp", "units", "combined")}


def record() -> dict:
    """Ask the ranker once, with a trace, and read the links once with the chainer's reader. Two loads, one after the
    other; never two engines at once."""
    from core import atlas_ranker as ar
    from core.knowledge_base import full_kb_paths
    from core.metta_runtime import get_runtime

    stored = Stored()
    outcome = ar.rank_atlas_outcome({**REQUEST, "trace_level": TRACE_LEVEL})
    if not outcome.get("ok"):
        raise RecordError(f"the ranker refused the request: {outcome.get('error')}")
    resp = outcome["response"]
    engine = resp["engine"]

    # the same knowledge base text, assembled the way `rank_atlas` assembles a service request
    blocks, _ = ar.assemble_application(full_kb_paths(pln_runner.atlas_stack(None)), None, [])
    blocks = ar.load_order(blocks)
    if ar.kb_version(blocks) != engine["kb_version"]:
        raise RecordError("the second load is not the knowledge base the ranker answered from")
    relevant = list(resp["relevant_mechanisms"]) + [b for b in resp["relevant_biomarkers"]
                                                    if b not in resp["relevant_mechanisms"]]
    step = _ReaderStep(blocks, ar.default_settings(trace=True), relevant, resp["disease_targets"])
    get_runtime().run_program(ar.engine_text(blocks), ["!(atlas-disease-target &self Nothing)"],
                              deadline_s=0.9 * pc.request_budget_s() or None, after_load=step)
    read = step.result
    if not isinstance(read, dict):
        raise RecordError("the second load returned nothing")

    # the chainer's link list, by how each link came to be and by the kinds of its two nodes
    by_origin = Counter(l[5] for l in read["links"])
    by_kind = Counter((l[5], stored.kind(l[0]), stored.kind(l[1]), l[2]) for l in read["links"])
    drugage = [l for l in read["links"] if l[5] == "drugage"]
    generated = sorted(n for n in engine["kb_files"] if n not in stored.paths and n.endswith(".metta")
                       and n != ar.LIBRARY_BLOCK)
    generated_effects = {n: sum(1 for _, a in read_forms(t) if a[0] == "Effect")
                         for n, t in blocks if n in generated}

    # the routes the read-out counted, and the links they are made of
    items = resp["items"]
    route_kinds = Counter(r["kind"] for it in items for r in it["routes"])
    animal_routes = [r for it in items if it.get("animal_lifespan") and it["animal_lifespan"]["in_score"]
                     for r in it["animal_lifespan"]["routes"]]
    on_routes: dict[tuple, set] = {}
    for it in items:
        for r in it["routes"]:
            for e in r["evidence"]:
                on_routes.setdefault((stored.kind(e["from"]), stored.kind(e["to"])), set()).add(e["evidence_id"])
    rules = Counter(rule["rule"] for it in items for c in it["trace"]["conclusions"] for s in c["steps"] for rule in s["rules"])
    checks = Counter()
    conclusions = product_equal = 0
    for it in items:
        for key in ("applications", "reproduced", "mismatched"):
            checks[key] += it["trace"]["check"][key]
        checks["omitted"] += int(it["trace"].get("omitted") or 0)
        for c in it["trace"]["conclusions"]:
            conclusions += 1
            product_equal += bool(c["readout"].get("strength_equals_product"))
    same_end = sum(1 for it in items
                   if any(n > 1 for n in Counter(r["nodes"][-1] for r in it["routes"]).values()))

    by_name = {it["name"]: it for it in items}
    walk, animal = by_name[WALK_ITEM], by_name[ANIMAL_ITEM]
    animal_path = animal["animal_lifespan"]["routes"][0]["nodes"]
    return {
        "schema": RECORD_SCHEMA,
        "request": {**REQUEST, "trace_level": TRACE_LEVEL},
        "answer": {"disease_symbol": resp["disease_symbol"], "disease_targets": resp["disease_targets"],
                   "windows": resp["windows"], "relevant_mechanisms": resp["relevant_mechanisms"],
                   "relevant_biomarkers": resp["relevant_biomarkers"], "items": len(items),
                   "not_scored": len(resp["not_scored"])},
        "engine": {k: engine[k] for k in ("runtime", "chainer", "ruleset", "mapping", "chain_confidence", "queue_size",
                                          "rungs", "leak", "discount", "links", "complete", "kb_version",
                                          "mortality_in_score", "drugage_rows")}
                  | {"kb_files": len(engine["kb_files"]), "translation_hops": len(engine["translation"]),
                     "skipped": len(engine["skipped"]), "warnings": len(engine["warnings"]),
                     "generated_files": generated_effects},
        "reader": {"links": len(read["links"]), "skipped": read["skipped"], "support_copies": read["support_copies"],
                   "leak": read["leak"],
                   "discount": read["discount"],
                   "by_origin": dict(sorted(by_origin.items())),
                   "by_kind": [{"origin": o, "from": f, "to": t, "sign": s, "links": n}
                               for (o, f, t, s), n in sorted(by_kind.items())],
                   "drugage": {"links": len(drugage), "compounds": len({l[0] for l in drugage}),
                               "pos": sum(1 for l in drugage if l[2] == "Pos"),
                               "neg": sum(1 for l in drugage if l[2] == "Neg"),
                               "candidate_links": sum(1 for l in drugage if l[0] in stored.candidates),
                               "candidate_compounds": len({l[0] for l in drugage if l[0] in stored.candidates})}},
        "routes": {"by_kind": dict(sorted(route_kinds.items())),
                   "by_links": {str(k): v for k, v in sorted(Counter(len(r["nodes"]) - 1 for it in items
                                                                     for r in it["routes"]).items())},
                   "animal_in_score": len(animal_routes),
                   "links_on_routes": [{"from": f, "to": t, "links": len(v)} for (f, t), v in sorted(on_routes.items())],
                   "items_with_two_routes_to_one_node": same_end},
        "trace": {"rules": dict(sorted(rules.items())), "check": dict(sorted(checks.items())),
                  "conclusions": conclusions, "strength_equals_product": product_equal},
        "sentences": read["sentences"],
        "walk": {"item": WALK_ITEM, "rank": walk["rank"], "score": walk["score"],
                 "protective": {k: walk["protective"][k] for k in ("strength", "confidence", "value", "read_out")},
                 "routes": [_trim_route(r) for r in walk["routes"]],
                 "conclusion": _trim_conclusion(_conclusion(walk["trace"], WALK_PATH))},
        "animal": {"item": ANIMAL_ITEM, "rank": animal["rank"], "score": animal["score"],
                   "disease_routes": len(animal["routes"]), "papers": len(animal["animal_lifespan"]["papers"]),
                   "translation_tier": engine["translation"][ANIMAL_ITEM],
                   "conclusion": _trim_conclusion(_conclusion(animal["trace"], animal_path))},
        "chain": {"source": CHAIN_SOURCE, "target": CHAIN_TARGET, "links": read["chain"]["links"],
                  "routes": read["chain"]["routes"],
                  "conclusions": [_trim_conclusion(c) for c in read["chain"]["trace"]["conclusions"]],
                  "check": read["chain"]["trace"]["check"]},
    }


def dump_json(data: Any) -> str:
    return json.dumps(data, indent=1, sort_keys=True, ensure_ascii=False) + "\n"


# ── the page ────────────────────────────────────────────────────────────────────

def _n(value: int) -> str:
    return f"{value:,}"


def _num(value: float, places: int = 4) -> str:
    """A number as the page shows it: up to `places` decimals, no trailing zeros."""
    text = f"{float(value):.{places}f}".rstrip("0").rstrip(".")
    return text if text not in ("", "-0") else "0"


def _tv(pair: Any, places: int = 4) -> str:
    return f"({_num(pair[0], places)}, {_num(pair[1], places)})"


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    if any("|" in str(c) for row in [header, *rows] for c in row):
        raise BuildError("a table cell holds a pipe character, which would split it in two")
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return out


def _library_form(text: str, head: str) -> str:
    """One top-level form of the library, as the file has it, found by how it starts."""
    for start, end in split_top_level_forms(text):
        if text[start:end].startswith(head):
            return text[start:end]
    raise BuildError(f"the library holds no form starting with {head!r}")


def _rule_count(text: str) -> int:
    return sum(1 for start, end in split_top_level_forms(text) if re.match(r"\(=\s*\(\|-", text[start:end]))


def _implication(src: str, dst: str, sign: str) -> str:
    target = f"(State {dst})"
    return f"(Implication (State {src}) {'(Not ' + target + ')' if sign == 'Neg' else target})"


def _steps_table(conclusion: dict) -> list[str]:
    rows = []
    for step in conclusion["steps"]:
        for rule in step["rules"]:
            premises = "<br>".join(f"`{p['term']}` {_tv(p['level1'])} / {_tv(p['level0'])}" for p in rule["premises"])
            c = rule["conclusion"]
            rows.append([str(step["hop"]), rule["rule"], premises,
                         f"`{c['term']}` {_tv(c['level1'])} / {_tv(c['level0'])}",
                         "(" + " ".join(str(i) for i in c["stamp"]) + ")"])
    return _table(["Link", "Rule", "Premises: term, truth value with the compound / without", "Conclusion", "Stamp"], rows)


def build(stored: Optional[Stored] = None, rec: Optional[dict] = None) -> str:
    from core.atlas_ranker import PROVENANCE_HEADS

    stored = stored or Stored()
    if rec is None:
        if not RECORD.is_file():
            raise BuildError(f"{RECORD.relative_to(REPO)} is missing: run `python -m scripts.atlas.link_types --record`")
        rec = json.loads(RECORD.read_text(encoding="utf-8"))
    if rec.get("schema") != RECORD_SCHEMA:
        raise BuildError("the record has another schema: run `python -m scripts.atlas.link_types --record`")
    stale = "the record is out of date; run `python -m scripts.atlas.link_types --record`"

    atlas = stored.effects(ATLAS_FILES)
    other_files = sorted(n for n in stored.paths if n not in ATLAS_FILES and n not in SAFETY_FILES)
    other = stored.effects(other_files)
    by_kind: dict[tuple, list[dict]] = {}
    for e in atlas:
        by_kind.setdefault(e["kind"], []).append(e)
    unknown = sorted(set(by_kind) - set(KIND_BY_KEY))
    if unknown:
        raise BuildError(f"the Atlas files hold an Effect of a kind this page does not describe: {unknown}")
    bad = [e["text"] for e in atlas if e["tv"] is None or e["sign"] not in ("Pos", "Neg") or e["source"] is None]
    if bad:
        raise BuildError(f"an Atlas Effect without a sign, a numeric truth value or a source note on the next line: {bad[:3]}")
    if stored.effects(SAFETY_FILES):
        raise BuildError("the safety files hold an Effect atom; the page says they hold none")
    tiers = stored.tiers()
    off_tier = [e["text"] for e in atlas if abs(tiers.get(e["source"][1], -1.0) - float(e["tv"][1])) > 1e-12]
    if off_tier:
        raise BuildError(f"an Atlas Effect whose confidence is not its tier's number: {off_tier[:3]}")
    stored_calls = [e for e in other if e["tv"] is None]

    eng, reader, routes = rec["engine"], rec["reader"], rec["routes"]
    # the record against the files: the chainer read every stored Effect atom, each claim once, and nothing else as one
    claims = len({e["atom"] for e in atlas + other})
    twice = [e for e in atlas + other if sum(1 for x in atlas + other if x["atom"] == e["atom"]) > 1]
    copies = len(atlas + other) - claims
    if reader["by_origin"].get("curated") != claims + reader["support_copies"] or reader["support_copies"] != copies:
        raise BuildError(stale)
    if reader["links"] + eng["translation_hops"] != eng["links"] or reader["skipped"] or eng["skipped"]:
        raise BuildError("the record's link counts do not add up to the ranker's")
    if any(eng["generated_files"].values()):
        raise BuildError("a generated file holds an Effect atom; the page says they hold none")
    if not eng["complete"] or rec["trace"]["check"]["mismatched"] or rec["trace"]["check"]["omitted"]:
        raise BuildError("the recorded run is not complete or its trace did not check; the page says both")
    chainer_kinds = Counter()
    for row in reader["by_kind"]:
        if row["origin"] == "curated":
            chainer_kinds[(row["from"], row["to"])] += row["links"]
    for key, links in by_kind.items():
        if chainer_kinds[key] != len(links) + sum(1 for e in other if e["kind"] == key):
            raise BuildError(stale)
    on = {(r["from"], r["to"]): r["links"] for r in routes["links_on_routes"]}
    if set(on) - set(KIND_BY_KEY):
        raise BuildError("a counted route of the recorded run uses a link of a kind this page does not describe")
    if {e["kind"] for e in other} & set(on):
        raise BuildError("a link stored outside the Atlas files may be on a counted route; the page says none is")

    library = LIBRARY.read_text(encoding="utf-8")
    header = " ".join(line.lstrip("; ") for line in library.split("\n")[:12])
    missing = [name for name in DROPPED_RULES + (DROPPED_LAST,) if name.lower() not in header.lower()]
    if missing:
        raise BuildError(f"the restricted library's header no longer names {missing} as dropped")
    rules_kept, rules_all = _rule_count(library), _rule_count(LIBRARY_FULL.read_text(encoding="utf-8"))
    chains = complete_chains(stored, atlas)
    examples = {pair: stored.find_effect(ATLAS_FILES, *pair) for pair in EXAMPLES}
    for pair, e in examples.items():
        sent = rec["sentences"].get(f"{pair[0]} -> {pair[1]}")
        if sent is None or sent["sign"] != e["sign"] or abs(sent["strength"] - float(e["tv"][0])) > 1e-12 or \
                abs(sent["confidence"] - float(e["tv"][1])) > 1e-12:
            raise BuildError(f"the record's sentence for {pair[0]} -> {pair[1]} is not the stored link's")
    leak = eng["leak"]

    L: list[str] = []
    add = L.append
    total = len(atlas)
    neg, pos = sum(1 for e in atlas if e["sign"] == "Neg"), sum(1 for e in atlas if e["sign"] == "Pos")
    pc_group = REQUEST["pc_groups"][0]
    answer = rec["answer"]

    add("# Link types in the Atlas knowledge base, and what the chainer reasons on")
    add("")
    add("For the PLN team. Written for item G5 of `ACTION_POINTS.md`, after the 18 December 2026 call, where Matthew Ikle "
        "asked whether a system should have a small core set of link types or many, and Nil Geisweiller asked to see the "
        "actual PLN statements. This page says what we store, what the chainer is given, and what is lost on the way.")
    add("")
    add("Every number on this page is produced by `scripts/atlas/link_types.py`. The counts are read from the "
        "knowledge-base files each time the page is built. The chainer's side comes from one recorded run "
        f"(`link_types_record.json`): a ranking for cardiovascular disease, male, PC group `{pc_group}`, with the "
        "reasoning trace switched on. `python -m scripts.atlas.link_types --check` fails if the page and its inputs "
        "disagree. Where a statement could not be checked against the code, section 8 says so.")
    add("")
    add("## 1. The short answer")
    add("")
    add(f"- **One link type carries a truth value.** It is `(Effect A B sign (stv s c))`. The Atlas files store {_n(total)} "
        f"of them, in {len(by_kind)} kinds by what A and B are (a drug and its target, a drug and a disease, a biomarker "
        f"and a disease, and so on). An eighth kind, a compound's effect on animal lifespan, is not stored: it is built "
        f"from database rows when a request arrives.")
    add("- **The chainer sees none of the kinds.** Each `Effect` is rewritten as one implication between two states: "
        "`(Implication (State A) (State B))` for `Pos`, `(Implication (State A) (Not (State B)))` for `Neg`. The chainer "
        f"is the vendored lib_pln restricted to {rules_kept} of its {rules_all} rules: Modus Ponens, Not-elimination and "
        "Revision.")
    add("- **Everything else is a fact with no truth value.** Which compounds are candidates, which disease is a subtype "
        "of which, which biomarker matters for which patient group, which study a link rests on. These facts decide which "
        "derived routes are counted and which are treated as independent evidence. No inference rule reads them.")
    add("- **What that loses.** A trial outcome, a drug binding its target and a genetic association are the same kind of "
        "premise to the rules. Strength and confidence mean different things on each, and the rules multiply them as if "
        "they meant the same thing. Section 7 lists the consequences; section 9 asks the question we cannot answer alone.")
    add("")
    add("## 2. Words used on this page")
    add("")
    add("- **Atlas.** The service that ranks interventions for one disease risk of one person. It returns compounds "
        "ordered by a score, each with the evidence behind it.")
    add(f"- **Atlas files.** The {len(ATLAS_FILES)} `.metta` files the ranker was built on: "
        + ", ".join(f"`{f}`" for f in ATLAS_FILES)
        + f". A request loads the whole application knowledge base ({eng['kb_files'] - 1} files and the chainer "
        "library); these are the part the ranking rests on.")
    add("- **Candidate, pool.** A candidate is a compound the knowledge base lists for a disease; the pool is all of them.")
    add("- **PC group.** A row of a table published with the LinAge2 biological-age clock (Fong et al. 2025): one "
        f"principal component of the clock's inputs for one sex, such as `{pc_group}`, with the diseases, ageing "
        "mechanisms and causes of death the paper associates with it. A request names the PC groups that contribute "
        "most to the person's risk.")
    add("- **Tier.** A named level of evidence with one confidence number, from a single table "
        f"(`kb/rules/epistemic_calibration.metta`): for example `MultipleHumanTrials` {_num(tiers['MultipleHumanTrials'])}, "
        f"`SingleHumanTrial` {_num(tiers['SingleHumanTrial'])}. The confidence of every `Effect` in the Atlas files is "
        "the number of the tier its source note names.")
    add("- **Route.** A chain of links from a candidate to the disease. The chainer derives one conclusion per route.")
    add("- **Evidence id, stamp.** Each link has an integer id. A conclusion's stamp is the set of ids it was derived "
        "from. lib_pln does not combine two premises whose stamps overlap.")
    add(f"- **Leak.** lib_pln's Modus Ponens gives the conclusion the strength {_num(leak)} when the premise has "
        "strength 0. We call that constant the leak.")
    add("")
    add("## 3. The one link that carries a truth value")
    add("")
    add("```")
    add("(Effect <from> <to> <Pos|Neg> (stv <strength> <confidence>))")
    add("```")
    add("")
    add("`Pos` means the first node raises the second, `Neg` means it lowers it. Strength is meant as the size of the "
        "effect, whatever its direction; confidence as the weight of the evidence. The link is declared in "
        "`kb/rules/pln_deduction.metta` as `(: Effect (-> Atom Atom Atom Atom Atom))`: all four arguments are untyped, "
        "so nothing checks what is linked to what. The kinds below are a convention of the builders. This page tells "
        "them apart the only way the knowledge base allows: by the prefix of a node's name (`Gene_`, `Pathway_`, "
        "`Mech_`, `Biomarker_`), and for diseases and compounds by the facts that list them.")
    add("")
    add("The file that introduced the link gives the reason for having one: deduction matches one shape whatever the "
        "source of a fact, and the raw records stay untouched beside it. That reason still holds. Section 7 is about its "
        "price.")
    add("")
    add("## 4. The kinds of `Effect`, with counts")
    add("")
    add(f"**Table 1. The {len(by_kind)} stored kinds.** {_n(total)} `Effect` atoms in the Atlas files: {_n(neg)} `Neg`, "
        f"{_n(pos)} `Pos`. Each atom is followed on the next line of its file by an `EffectSource` fact naming the "
        "source; the sixth column counts those by their kind of source.")
    add("")
    rows = []
    for k in KINDS:
        links = by_kind.get(k["key"], [])
        files = Counter(e["file"] for e in links)
        srcs = Counter(e["source"][0] for e in links)
        rows.append([f"{k['name']}: {k['what']}", _n(len(links)),
                     _n(sum(1 for e in links if e["sign"] == "Neg")), _n(sum(1 for e in links if e["sign"] == "Pos")),
                     k["sign"], ", ".join(f"{name} {_n(n)}" for name, n in sorted(srcs.items(), key=lambda kv: (-kv[1], kv[0]))),
                     ", ".join(f"`{f}` {_n(n)}" for f, n in sorted(files.items()))])
    L.extend(_table(["Kind (from, to)", "Links", "`Neg`", "`Pos`", "Where the sign comes from", "Source notes by kind",
                     "Files"], rows))
    add("")
    if twice:
        first = twice[0]
        add(f"{_n(copies)} of these atoms is the same claim written twice, each time with another citation "
            f"(`{first['from']}` to `{first['to']}`: {' and '.join(e['reference'] for e in twice)}). The engine holds "
            "the claim once; the ranker gives the second citation a link and an evidence id of its own.")
        add("")
    add("**Table 2. What strength and confidence are on each kind.** The same two numbers, filled by a different rule per "
        "kind. The value columns are counted from the files.")
    add("")
    rows = []
    for k in KINDS:
        links = by_kind.get(k["key"], [])
        strengths = Counter(float(e["tv"][0]) for e in links)
        tier_counts = Counter(e["source"][1] for e in links)
        top = sorted(strengths.items(), key=lambda kv: (-kv[1], kv[0]))
        shown = ", ".join(f"{_num(v, 6)} ({_n(n)})" for v, n in top[:3])
        if len(top) > 3:
            shown += f", and {_n(len(top) - 3)} other values between {_num(min(strengths), 6)} and {_num(max(strengths), 6)}"
        rows.append([k["name"], k["strength"], shown, k["confidence"],
                     ", ".join(f"`{t}` {_num(tiers[t])} ({_n(n)})"
                               for t, n in sorted(tier_counts.items(), key=lambda kv: (-kv[1], kv[0])))])
    L.extend(_table(["Kind", "Strength is", "Strength values (links)", "Confidence is", "Tiers (links)"], rows))
    add("")
    floor = sum(1 for e in atlas if float(e["tv"][0]) == 0.5)
    add(f"{_n(floor)} of the {_n(total)} links ({100 * floor / total:.0f}%) carry the strength 0.5, the builders' floor "
        "for \"a direction is established, no size is\". On those links the strength says nothing about the size of the "
        "effect.")
    add("")
    add("### Links built when a request arrives")
    add("")
    d = reader["drugage"]
    add(f"- **Compound to animal lifespan** (the eighth kind). The rows of the DrugAge database (`UsesIntervention`, "
        f"`AvgLifespanChangePercent`, `UsesSpecies` and others; {_n(eng['drugage_rows'])} rows in this build) carry no "
        "truth value. A rule (`drugage-effect` in `kb/rules/drugage_calibration.metta`) turns one row into "
        "`(Effect <compound> Lifespan <sign> (stv s c))`: the sign is the sign of the reported change in lifespan, the "
        "strength is |change| / (|change| + a constant), the confidence is a tier by the animal's clade, lowered when "
        "the result was not significant (rows of the Interventions Testing Program have a tier of their own). Python "
        "then pools a compound's rows by paper, with a port of lib_pln's revision formula, into at most one "
        f"lifespan-raising and one lifespan-lowering link per compound. In the recorded run the chainer was given "
        f"{_n(d['links'])} such links for {_n(d['compounds'])} compounds ({_n(d['pos'])} `Pos`, {_n(d['neg'])} `Neg`); "
        f"{_n(d['candidate_links'])} of them, for {_n(d['candidate_compounds'])} compounds, start at a compound that is "
        "a candidate of some Atlas pool.")
    add(f"- **Animal lifespan to human lifespan.** One link per candidate of the request with animal evidence "
        f"({_n(eng['translation_hops'])} in the recorded run), `Pos`, strength 1.0. Its confidence is the tier "
        f"`AnimalStudies_Replicated` ({_num(tiers['AnimalStudies_Replicated'])}) when any of the compound's rows is in a "
        f"vertebrate, else `AnimalStudies_Single` ({_num(tiers['AnimalStudies_Single'])}) (`atlas-translation` in "
        "`atlas_ranking.metta`). It stands for the step from animals to people. The ranker renames the end of the "
        "DrugAge link to `AnimalLifespan` and puts this link between it and `Lifespan`.")
    add("- **Lifespan to mortality.** One stored link outside the Atlas files, `(Effect Lifespan Mortality Neg (stv 1.0 "
        "1.0))` in `kb/rules/drugage_calibration.metta`. It turns \"raises lifespan\" into \"lowers mortality\" so that "
        "one sign convention (`Neg` is good) holds everywhere.")
    add("")
    add("### Other links in the loaded knowledge base")
    add("")
    recs = reader["by_origin"].get("record", 0)
    add(f"A request loads the whole application knowledge base, so the chainer's reader also finds the {_n(len(other))} "
        f"`Effect` atoms stored outside the Atlas files (in " + ", ".join(f"`{f}`" for f in sorted({e['file'] for e in other}))
        + f") and lifts {_n(recs)} hazard-ratio records (`HasPredictor`, `HasOutcome`, `EffectValue`) into links. Apart "
        "from the lifespan-to-mortality link these belong to other parts of the application (the GrimAge, hallmark, "
        "LinAge2 and supplement layers). "
        + (f"{_n(len(stored_calls))} of the {_n(len(other))} write the truth value over several lines or with a call "
           "to the tier table, which the runtime evaluates at load. " if stored_calls else "")
        + "A record link can end a chain and never continue one, and the Atlas read-out does not count a route that ends "
        "on one. None of these links is on a counted disease route of the recorded run; the lifespan-to-mortality link "
        "is the last link of every animal lifespan route.")
    add("")
    add(f"In total the ranker reports {_n(eng['links'])} links in the recorded run: "
        f"{_n(reader['by_origin'].get('curated', 0))} from the stored `Effect` atoms ({_n(total)} in the Atlas files and "
        f"{_n(len(other))} outside), {_n(d['links'])} pooled DrugAge links, {_n(recs)} records and "
        f"{_n(eng['translation_hops'])} animal-to-human links. None was skipped.")
    add("")
    add("## 5. From `Effect` to the statement the chainer reasons on")
    add("")
    add("The mapping is in `pln_chat/core/pln_chainer.py` (class `_Encoding`, function `_run`). It was checked for this "
        "page against the code, against the sentences that class produced in the recorded run, and against the rule "
        "applications in the trace.")
    add("")
    add("1. A node X becomes the term `(State X)`. There is no sentence about a node on its own and no base rate.")
    add("2. A link `(Effect A B Pos (stv s c))` with evidence id k becomes the sentence "
        "`((Implication (State A) (State B)) (stv q c))` with stamp `(k)`.")
    add("3. A link with sign `Neg` becomes `((Implication (State A) (Not (State B))) (stv q c))`.")
    add(f"4. The strength of the sentence is not s but q = e + (1 - e) s, where e = {_num(leak)} is the leak, read from "
        "the library when it loads. Step 6 says why.")
    add("5. The candidate A is asserted as the one premise `((State A) (stv 1.0 1.0))` with stamp `(0)`, and the "
        "derivation is run. Then it is run again with `((State A) (stv 0.0 1.0))`.")
    add("6. A route's reported strength is the difference between the two runs, divided by (1 - e) once per link. "
        "Modus Ponens and Not-elimination are linear in the premise's strength, so that difference is exactly the "
        "product of the link strengths s. The sign is `Neg` when the route has an odd number of `Neg` links.")
    add("")
    add("The names sent to the engine are opaque (`n0`, `n1`, ...), so that no compound name can collide with a form "
        "the engine's sandbox refuses. For the first example of Table 3 the sentence as sent in the recorded run was:")
    add("")
    first_sent = rec["sentences"][f"{EXAMPLES[0][0]} -> {EXAMPLES[0][1]}"]
    add("```")
    add(first_sent["as_sent"])
    add("```")
    add("")
    add(f"with `{first_sent['opaque']['from']}` standing for `{EXAMPLES[0][0]}` and `{first_sent['opaque']['to']}` for "
        f"`{EXAMPLES[0][1]}`.")
    add("")
    add("### The rules")
    add("")
    add(f"The chainer is patham9's PLN as ported to PeTTa (`vendor/pln_fork/`, provenance in `PROVENANCE.md`), cut down "
        f"by a script to {rules_kept} of its {rules_all} inference rules. The three kept rules and their formulas, as the "
        "file has them:")
    add("")
    add("```")
    for head in ("(= (Truth_ModusPonens", "(= (Truth_Negation", "(= (Truth_Revision"):
        add(_library_form(library, head))
    add("")
    for head in ("(= (|- ($A $T1)", "(= (|- ((Not $A) $T))", "(= (|- ($T $T1)"):
        add(_library_form(library, head))
    add("```")
    add("")
    add("Left out: " + ", ".join(DROPPED_RULES) + f" and {DROPPED_LAST}, together with the consistency checks on node "
        "probabilities. Nothing that is kept needs a base rate.")
    add("")
    add("Inside a derivation only Modus Ponens and Not-elimination fire. The derivation starts with one task, the "
        "premise about the candidate, so every task carries the id 0 in its stamp. A two-premise rule pairs a task with "
        "a belief whose stamp is disjoint from the task's, which leaves only the link sentences; and Revision needs "
        "both premises to be about the same term, which a state and an implication never are. This is an argument from "
        "the library's `PLN.Derive` and our `_run`; the recorded run is consistent with it: "
        f"{_n(rec['trace']['rules'].get('ModusPonens', 0))} applications of Modus Ponens and "
        f"{_n(rec['trace']['rules'].get('NegationElimination', 0))} of Not-elimination are in the trace, and for "
        f"{_n(routes['items_with_two_routes_to_one_node'])} of the {_n(answer['items'])} ranked compounds two routes "
        "end on the same node and stay two conclusions. Revision is applied later, by the read-out (\"After the "
        "chainer\" below).")
    add("")
    add("### One real link of each kind")
    add("")
    add("**Table 3.** The stored atom, where it is stored, and the statement the chainer is given for it, with the "
        "strength q of step 4.")
    add("")
    rows = []
    for pair in EXAMPLES:
        e = examples[pair]
        sent = rec["sentences"][f"{pair[0]} -> {pair[1]}"]
        rows.append([KIND_BY_KEY[e["kind"]]["name"], f"`{e['text']}`", f"`{e['file']}:{e['line']}`",
                     f"`{_implication(e['from'], e['to'], e['sign'])}` {_tv((sent['q'], sent['confidence']), 6)}"])
    L.extend(_table(["Kind", "Stored atom", "File", "Statement given to the chainer (strength, confidence)"], rows))
    add("")
    add("What each of these links rests on, as its `EffectSource` fact records it:")
    add("")
    for pair in EXAMPLES:
        e = examples[pair]
        ref = e["reference"]
        if len(ref) > 150:
            ref = ref[:150].rsplit(" ", 1)[0] + " ..."
        ids = stored.evidence_ids(*pair)
        add(f"- `{pair[0]}` to `{pair[1]}`: {e['source'][0]}, tier `{e['source'][1]}`, reference \"{ref}\""
            + (f"; study ids {', '.join(ids)}" if ids else "") + ".")
    add("")
    add("### One route, rule by rule")
    add("")
    walk = rec["walk"]
    wc = walk["conclusion"]
    ro = wc["readout"]
    add(f"From the recorded run: `{'` to `'.join(wc['path'])}`, one of the routes of {walk['item']}. The link strengths "
        f"are {' and '.join(_num(s['link']['strength']) for s in wc['steps'])}, the confidences "
        f"{' and '.join(_num(s['link']['confidence']) for s in wc['steps'])}. Each truth value is given twice: with the "
        "compound asserted, and without. These are the values `PLN.Derive` left in its belief list, read back, not "
        "recomputed.")
    add("")
    L.extend(_steps_table(wc))
    add("")
    add(f"The read-out, which is ours and not a PLN rule: strength = |{_num(ro['level1'])} - {_num(ro['level0'])}| / "
        f"{_num(ro['divisor'])} = {_num(wc['strength'])}, the product of the two link strengths; sign `{wc['sign']}`; "
        f"confidence = the library's {_num(ro['library_confidence'])} (the product of the two confidences) times "
        f"{_num(ro['confidence_factor'])} = {_num(wc['confidence'])}. The factor is {_num(eng['discount'])} per link after "
        "the first, a discount the application had before lib_pln was adopted and has kept "
        f"(`chain_confidence: {eng['chain_confidence']}`).")
    add("")
    t = rec["trace"]
    add(f"Over the whole recorded run the trace holds {_n(t['conclusions'])} conclusions. For "
        f"{_n(t['strength_equals_product'])} of them the reported strength equals the product of the link strengths. "
        f"{_n(t['check']['applications'])} rule applications were recomputed with the library's own `Truth_` functions; "
        f"{_n(t['check']['reproduced'])} matched and {_n(t['check']['mismatched'])} did not.")
    add("")
    add("That is the honest summary of the mapping: **the numbers the chainer returns are the numbers a plain product of "
        "strengths and confidences gives.** The encoding was built to make it so. What lib_pln contributes is the "
        "enumeration of routes, the stamp rule (a link is used once on a route, so a cycle ends), and the bounded queues "
        f"with a test of completeness (queue size {_n(eng['queue_size'])} in this run, every derivation complete).")
    add("")
    add("### A chain through a mechanism")
    add("")
    ch = rec["chain"]
    cc = next((c for c in ch["conclusions"] if c["path"][-1] == CHAIN_TARGET and len(c["path"]) == 5), None)
    if cc is None:
        raise BuildError("the record holds no four-link chain to the target")
    add(f"The four mechanism-side kinds of Table 3 form one chain: `{'` to `'.join(cc['path'])}`. For this page the "
        "chainer was asked to derive it, in a second load of the same knowledge base and with the functions the ranker "
        f"uses ({_n(ch['check']['applications'])} rule applications, {_n(ch['check']['reproduced'])} reproduced):")
    add("")
    L.extend(_steps_table(cc))
    add("")
    cro = cc["readout"]
    chain_value = cc["strength"] * cc["confidence"]
    floor_link = min((e for e in by_kind[("Compound", "Disease")] if float(e["tv"][0]) == 0.5),
                     key=lambda e: -float(e["tv"][1]))
    floor_value = float(floor_link["tv"][0]) * float(floor_link["tv"][1])
    add(f"Read-out: strength {_num(cc['strength'])} = "
        f"{' x '.join(_num(s['link']['strength']) for s in cc['steps'])}, sign `{cc['sign']}`, confidence "
        f"{_num(cro['library_confidence'])} x {_num(cro['confidence_factor'])} = {_num(cc['confidence'])}. In words: a "
        "database entry that a drug inhibits a protein, a sentence about the protein's function, a review's statement "
        "about a pathway and one randomized trial are multiplied into \"adalimumab lowers cardiovascular disease, "
        f"strength {_num(cc['strength'], 2)}\".")
    add("")
    add(f"No request counts this chain: {CHAIN_SOURCE} is not in the candidate pool of cardiovascular disease. That is "
        f"the general state of the mechanism side, for two reasons. First, few chains are complete: with "
        f"{_n(len(by_kind[('Gene', 'Pathway')]))} gene-to-pathway links, {_n(chains['compounds'])} compounds have a signed "
        f"chain of the four kinds to some disease ({_n(chains['pairs'])} pairs of a compound and a disease), and for "
        f"{_n(chains['usable_compounds'])} of them the chain ends at a disease whose pool holds the compound. A request "
        "counts such a chain only when its PC groups list the mechanism. Second, a complete chain multiplies down: this "
        f"one is worth strength x confidence = {_num(chain_value)}, against {_num(floor_value)} for an approved drug's "
        f"link at the floor strength. In the recorded run the counted routes are "
        f"{_n(routes['by_kind'].get('direct', 0))} of one link (compound to disease), "
        f"{_n(routes['by_kind'].get('biomarker', 0))} of two links through a biomarker, "
        f"{_n(routes['by_kind'].get('mechanistic', 0))} through a mechanism, and {_n(routes['animal_in_score'])} "
        "through animal lifespan.")
    add("")
    add("**Table 4. Stored links against links on a counted disease route, in the recorded run.**")
    add("")
    rows = [[k["name"], _n(len(by_kind.get(k["key"], []))), _n(on.get(k["key"], 0))] for k in KINDS]
    L.extend(_table(["Kind", "Stored", "On a counted route of this request"], rows))
    add("")
    add("A request for another disease or PC group counts other links, so the last column is this request's, not the "
        "knowledge base's.")
    add("")
    add("### The request-time links on a route")
    add("")
    an = rec["animal"]
    ac = an["conclusion"]
    add(f"`{'` to `'.join(ac['path'])}` for {an['item']}, from the same recorded run (the first link pools "
        f"{_n(an['papers'])} papers; translation tier `{an['translation_tier']}`):")
    add("")
    L.extend(_steps_table(ac))
    add("")
    add(f"Read-out: strength {_num(ac['strength'])}, sign `{ac['sign']}`, confidence {_num(ac['confidence'])}. "
        + (f"{an['item']} has no counted disease route in this request, so this is all of its score; it is ranked "
           f"{_n(an['rank'])} of {_n(answer['items'])}." if an["disease_routes"] == 0 else
           f"{an['item']} is ranked {_n(an['rank'])} of {_n(answer['items'])}."))
    add("")
    add("### After the chainer")
    add("")
    add("The chainer's conclusions are routes. What turns routes into a ranking is in `atlas_ranking.metta` and "
        "`pln_chat/core/atlas_ranker.py`, and is not chaining:")
    add("")
    add("- A route counts when it ends at the disease or a subtype, and either is a single compound-to-disease link or "
        "passes through a mechanism or biomarker that the request's PC groups make relevant. A route to mortality "
        "through animal lifespan counts when a requested PC group lists the disease as a cause of death.")
    add("- Counted routes of one sign are combined with the library's `Truth_Revision`, best first, each route joined "
        "only if it shares no evidence unit with those already taken. An evidence unit is a link's id, or a study id "
        "when an `EvidenceId` fact says two links rest on one study.")
    add("- The value of a side (protective or harmful) is the larger strength times confidence of its best route and "
        "of the revised conclusion. The score is the protective value minus the harmful value.")
    add("")
    wp = walk["protective"]
    add(f"For {walk['item']} in the recorded run: {_n(len(walk['routes']))} counted routes, of which "
        f"{_n(sum(1 for r in walk['routes'] if r['combined']))} entered the revision, because the others share an "
        f"evidence unit with it (the same trial or the same approval); protective value {_num(wp['value'])} = "
        f"{_num(wp['strength'], 6)} x {_num(wp['confidence'])}, read from the {wp['read_out'].replace('_', ' ')}; rank "
        f"{_n(walk['rank'])}.")
    add("")
    add("## 6. Facts that carry no truth value")
    add("")
    counts: dict[str, int] = Counter()
    for name in ATLAS_FILES:
        for _, a in stored.forms[name]:
            if a[0] not in ("Effect", ":", "="):
                counts[a[0]] += 1
    undescribed = sorted(set(counts) - set(FACTS))
    if undescribed:
        raise BuildError(f"the Atlas files hold a fact this page does not describe: {undescribed}")
    not_loaded = {h.strip("( ") for h in PROVENANCE_HEADS}
    add(f"The Atlas files hold {_n(sum(counts.values()))} facts of {len(counts)} kinds beside the {_n(total)} `Effect` "
        "atoms (type declarations and rule definitions not counted). None has a truth value. They are grouped below by "
        "who reads them during a request. The last column says whether the fact is in the text the engine loads; the "
        "ranker leaves the provenance lines out to save memory.")
    add("")
    for reader_key in ("engine", "python", "none"):
        heads = [h for h in FACTS if FACTS[h][0] == reader_key and h in counts]
        add(f"**{READER_WORDS[reader_key]}.**")
        add("")
        rows = [[f"`{h}`", _n(counts[h]), FACTS[h][1], "no" if h in not_loaded else "yes"] for h in heads]
        L.extend(_table(["Fact", "Atoms", "Used for", "Loaded"], rows))
        add("")
    safety_heads = Counter(a[0] for name in SAFETY_FILES for _, a in stored.forms[name] if a[0] not in (":", "=", "Effect"))
    add("Three of these deserve a sentence each, because they do work a PLN rule might be expected to do:")
    add("")
    add("- **`Inheritance`** is not used by any inference rule. `atlas-disease-target` collects a disease and its "
        "subtypes, four levels down, and a route that ends at any of them counts for the disease with its truth value "
        f"unchanged. In the recorded request `{answer['disease_symbol']}` stands for "
        f"{_n(len(answer['disease_targets']))} nodes ({', '.join('`' + x + '`' for x in answer['disease_targets'])}). "
        "Evidence about heart attack is evidence about cardiovascular disease at full strength. The same predicate "
        "also files species under `Vertebrate`, which picks the tier of the animal-to-human link.")
    add("- **`EvidenceId`** is our independence judgement. It is what stops one trial, restated as a drug-to-disease "
        "link and a drug-to-biomarker link, from being revised with itself.")
    add("- **`HumanNull`** has no truth value in the file and gets one at request time: strength 0.0 at its tier's "
        "confidence, revised into the protective side, so that a trial that found nothing lowers the score.")
    add("")
    add(f"The same load also holds the patient-safety facts ({_n(sum(safety_heads.values()))} atoms: "
        + ", ".join(f"`{h}`" for h in sorted(safety_heads))
        + "), which are queried only when a request describes a patient, the DrugAge rows, and the facts of the rest of "
        "the application. None of those is an `Effect`.")
    add("")
    add("## 7. What a single predicate loses")
    add("")
    add("Stated plainly: **the rules do not tell a trial outcome, a binding fact and a genetic association apart.** "
        "All three reach the chainer as `(Implication (State A) (State B))` or its negated form, and the same Modus "
        "Ponens formula is applied to each. Three links from Table 3, side by side:")
    add("")
    trio = [EXAMPLES[0], EXAMPLES[3], EXAMPLES[2]]
    what = {EXAMPLES[0]: "an approved drug's link, graded by a randomized trial's hazard ratio for a disease outcome",
            EXAMPLES[3]: "a database entry that the drug inhibits the protein",
            EXAMPLES[2]: "a genetic (Mendelian randomization) estimate that the biomarker causes the disease"}
    rows = [[f"`{p[0]}` to `{p[1]}`", what[p], examples[p]["sign"], _num(float(examples[p]["tv"][0]), 6),
             _num(float(examples[p]["tv"][1]))] for p in trio]
    L.extend(_table(["Link", "What the source is", "Sign", "Strength", "Confidence"], rows))
    add("")
    s_trial, s_bind = float(examples[EXAMPLES[0]]["tv"][0]), float(examples[EXAMPLES[3]]["tv"][0])
    c_trial, c_bind = float(examples[EXAMPLES[0]]["tv"][1]), float(examples[EXAMPLES[3]]["tv"][1])
    if s_bind > s_trial and c_bind == c_trial:
        add("The binding fact has the highest strength of the three and the same confidence as the outcome trial. "
            f"Nothing in the rules knows that {_num(s_bind)} is a constant chosen for \"direct interaction\" and that "
            f"{_num(s_trial, 6)} was computed from a hazard ratio.")
        add("")
    add("What follows from it, each point checked against the code or the files:")
    add("")
    animal_c = ac["steps"][0]["link"]["confidence"]
    top_tier = max(tiers[e["source"][1]] for e in atlas)
    add("1. **Strength is not one quantity.** By kind it is a function of a hazard ratio, a constant for a kind of "
        "interaction, a constant for a kind of statement, a function of a percent change in animal lifespan, or a "
        f"placeholder ({100 * floor / total:.0f}% of stored links carry the floor 0.5). Modus Ponens uses each as the "
        "probability of the consequent given the antecedent, and a route's strength is their product.")
    add("2. **Confidence is not one quantity either.** On a stored link it is always a tier's number, but the tier "
        "describes different things: the design of the study behind the link, or (compound to gene) how far the drug "
        "got in clinical development, or (gene to pathway) a fixed stand-in for textbook knowledge. Revision turns "
        "each into a weight, w = c / (1 - c), and adds the weights. Pooled the same way, the "
        f"{_n(an['papers'])} animal papers behind {an['item']}'s lifespan link give it a confidence of "
        f"{_num(animal_c)}, above the highest tier of any stored human link ({_num(top_tier)}).")
    add("3. **Association and causation look the same.** A cohort's association, a randomized trial and a Mendelian "
        "randomization estimate differ in the tier, which lowers or raises the confidence. Nothing marks a link as "
        "causal or not, and no rule treats a chain of two associations differently from a chain of two causal links.")
    add("4. **A surrogate is not marked as one.** That a route goes through a biomarker is known only from the "
        "`Biomarker_` prefix of a node name. One rule uses it, in Python: a protective route through a biomarker is "
        "dropped when it rests on a study that measured the outcome itself and found nothing.")
    add("5. **Transfer between populations is one hand-made link.** Animal to human is the `AnimalLifespan` to "
        f"`Lifespan` link with a confidence of {_num(tiers['AnimalStudies_Replicated'])} or "
        f"{_num(tiers['AnimalStudies_Single'])}. Subtype to parent disease is no link at all (section 6). Trial "
        "population to the person asked about is not represented.")
    add("6. **There is no deduction with base rates.** With no node probabilities, strengths simply multiply, so a "
        "long chain's strength falls toward zero whatever its links mean (the mechanism chain of section 5). Today's "
        "answers come from routes of one and two links (Table 4), which is why the difference between kinds has not "
        "yet shown up as a wrong ranking. It will as soon as longer routes count.")
    add("7. **Relevance to the person is outside the logic.** Which mechanisms and biomarkers matter for a PC group is "
        "decided by matching facts, and a route is either counted in full or not at all.")
    add("")
    add("Where the kind of a link does enter, all of it outside the inference rules: the builders choose the strength "
        "rule and the tier by kind (Table 2); the read-out reads node names to decide relevance and to recognise a "
        "surrogate; and each item reports, for the reader only, which kinds of evidence it has.")
    add("")
    add("## 8. What this page could not verify")
    add("")
    add("- **That the vendored rules are the rules the PLN team would recognise.** We checked our use of the library "
        "against the library file. We did not check the library's formulas against the PLN book or against current "
        "PLN; the comments in the file cite the book's sections 5.7.1 and 5.10.2, and we take that on trust.")
    add("- **That Revision never fires inside a derivation** is an argument from reading the code, supported by the "
        "recorded run. The trace is built along routes, so it would not show a revision if one happened, and no test "
        "exercises the claim directly.")
    add("- **The last sentence of point 6 in section 7** is a prediction, not a finding.")
    add("- **The medical content of the links.** The source of every sign is recorded in the data snapshots under "
        "`data/atlas/`, and for a link with a PubMed source the builders check a quoted sentence against the PubMed "
        "record. This page re-checked none of that and makes no claim that the links are medically right.")
    add("- **The numbers of one request.** Tables 1 and 2 and section 6 describe the stored knowledge base and hold for "
        "every request. The route counts, Table 4 and the worked routes are those of one request (cardiovascular "
        f"disease, male, `{pc_group}`, {'all' if len(answer['windows']) > 2 else 'one'} risk "
        f"window{'s' if len(answer['windows']) > 2 else ''}) on knowledge base version `{eng['kb_version'][:12]}`. No "
        "other request was recorded for this page.")
    add("- **Other chainers.** PeTTaChainer and the current `trueagi-io/PLN` are other chainers with their own "
        "truth-value rules. Nothing on this page was run on them; `docs/pettachainer_spike/RESULTS.md` reports four small "
        "cases run on PeTTaChainer.")
    add("")
    add("## 9. The open question")
    add("")
    add("This is decision 4 of `ACTION_POINTS.md` (\"How do strength and transfer work?\"). The decision is ours to "
        "take, and we do not want to take it without the PLN team: **how should strength and transfer work across "
        "links this different?**")
    add("")
    add("Concretely, with the kinds of Table 1 in front of you:")
    add("")
    add("- **One predicate or several?** We could keep `Effect` and attach the kind as a fact, or store a trial "
        "outcome, a binding fact and a genetic association as different link types (or as `Evaluation` links over "
        "different predicates) with a rule for each. Which does PLN want, and what should a rule that crosses kinds "
        "look like?")
    add("- **What should strength be on each kind?** For a trial that reports both arms' counts we can now write a "
        "conditional probability and its complement (`TWO_SIDED_RULES.md`). For a hazard ratio, a change in a "
        "continuous biomarker, a per-unit genetic estimate and a binding fact we have no agreed mapping to a "
        "probability; today the first uses a saturating function and the others a constant.")
    add("- **How should an association be carried as against a causal estimate?** A lower confidence is all we have. Is "
        "there a PLN form for \"A predicts B\" that does not license \"intervening on A changes B\"?")
    add("- **How should evidence transfer?** From animals to people, from a subtype to its parent disease, from a "
        "trial's population to one person, and from a biomarker to the outcome it stands for. Each is now either a "
        "constant link or no step at all. Should each be an explicit rule with its own truth value, and is "
        "`Inheritance` the right link for it?")
    add("- **Does deduction need base rates here?** Without node probabilities we cannot use the deduction formula, and "
        "chains multiply. Is there a sensible prior for \"this disease state\" or \"this pathway is active\", or is "
        "Modus Ponens on implications the right tool and the chains should simply stay short?")
    add("")
    add("We would rather change the representation once, on your advice, than tune numbers on a form that cannot "
        "express the difference between these links.")
    add("")
    return "\n".join(L)


# ── command line ────────────────────────────────────────────────────────────────

def main(argv: Optional[list] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--record", action="store_true", help="run the engine and write the record")
    parser.add_argument("--check", action="store_true", help="write nothing; exit 1 if anything on disk differs")
    args = parser.parse_args(argv)
    if args.record:
        text = dump_json(record())
        if args.check:
            if not RECORD.is_file() or RECORD.read_text(encoding="utf-8") != text:
                print(f"{RECORD.relative_to(REPO)} is not what the engine returns today", file=sys.stderr)
                return 1
            print(f"{RECORD.relative_to(REPO)} is up to date")
            return 0
        RECORD.write_text(text, encoding="utf-8")
        print(f"wrote {RECORD.relative_to(REPO)}")
    try:
        page = build()
    except BuildError as exc:
        print(f"link_types: {exc}", file=sys.stderr)
        return 1
    if args.check:
        if not PAGE.is_file() or PAGE.read_text(encoding="utf-8") != page:
            print(f"{PAGE.relative_to(REPO)} is not what the script builds today", file=sys.stderr)
            return 1
        print(f"{PAGE.relative_to(REPO)} is up to date")
        return 0
    PAGE.write_text(page, encoding="utf-8")
    print(f"wrote {PAGE.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
