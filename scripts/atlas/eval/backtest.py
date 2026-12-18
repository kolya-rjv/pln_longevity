"""Backtest: do the atlas ranker's indirect routes predict what human trials found?

    PETTA_HOME=<PeTTa checkout> ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.backtest           # hold out, rank, report
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.backtest --reuse                               # re-value the stored runs
    ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.backtest --limit 20 --label dry --report /tmp/r.md --json /tmp/r.json
    PETTA_HOME=<PeTTa checkout> ../pln_longevity/.venv/bin/python -m scripts.atlas.eval.backtest --trial-outcomes   # with the registry-drawn set

What it does (package D of call_transcripts/action_points_2026-12-11.md)
-----------------------------------------------------------------------
The ranker's truth values are hand-set (a tier table, 0.9 per extra hop, the animal -> human translation constants). The
only outcomes the knowledge base holds to check them against are its own direct human results. So, for every
(compound, disease) pair with such a result:

* the unit and its label come from the record itself: a direct `Effect <compound> <disease>` link of a human-trial tier is
  `benefit` (Neg) or `harm` (Pos), a `HumanNull` is `null`, and a pair whose records disagree is `mixed`;
* the result is hidden: the ranker is run on a copy of the knowledge base from which the compound's direct links to the
  disease and its subtypes, its human nulls there, and every other link that rests on one of the same studies (the same
  `EvidenceId`, or an EffectSource reference citing the same PMID) are left out. The copy is written to a temporary folder
  (the changed files only, same names, the removed lines left empty so every file:line stays valid) and handed to
  `rank_atlas(..., kb_files=...)`; no file of the repository is touched;
* the prediction is what the ranker then derives for the pair from what is left (mechanism, biomarker and animal
  lifespan routes): the protective value, the harmful value and the score, under each truth-value policy (the policies
  of `tv_policy_report.policy_specs()` plus `legacy`). A run stores the routes with the truth value of every link, and
  they are valued by `atlas_tv.revalue_item`, the function `atlas_tv.revalue_response` applies to each item of a
  response (tests/test_atlas_backtest.py pins that both give the same numbers);
* the report compares prediction and label per policy (AUC with an interval, agreement by score bin), per route pattern
  (the kinds of node along a route), lists every non-benefit unit one by one, and lists trials the repository's own
  source notes describe as failed but the knowledge base does not hold as a null.

With `--trial-outcomes [FILE]` (item D1; default data/atlas/trial_outcomes.json, drawn from ClinicalTrials.gov by the
rule of docs/atlas_pln/eval/TRIAL_OUTCOMES.md) each record of that file, a trial's result for one compound and one
disease, is a further unit. It is held out as the others are, and the trial's own identifiers (its NCT id and the PMIDs
the registry links to it) are hidden with it; a compound outside the disease's pool is ranked by an audit request with
the outside lookup off. Nothing is added to the knowledge base. The report gains one section: the class balance, then
each rule set on the knowledge base's own units, on the registry-drawn units alone and on both, the differences between
rule sets with their own intervals, and the same on other cuts. Without the option the report is what it was.

Timing (measured 2026-12-12 on the development machine): one held-out request takes about 1.1 s, 0.15 s of it in the
engine and the rest starting the PeTTa child and loading the knowledge base. 749 units x 2 sexes is about 1,500 requests,
28 minutes one after another, so the loop runs `--workers` requests at a time (default 6: 311 s for all of them when
measured). Every unit is run; nothing is sampled.

Outputs: docs/atlas_pln/eval/BACKTEST_REPORT.md and docs/atlas_pln/eval/backtest_report.json (both generated, no time
stamp or duration in either, so a second run writes the same bytes). The per-unit runs are stored under
docs/atlas_pln/eval/runs/<label>/units/ (git-ignored) for `--reuse`. Nothing here tunes a number: bins, patterns and
rules are fixed in this file and a figure that looks bad is reported as it is.
"""
from __future__ import annotations

import argparse
import bisect
import collections
import concurrent.futures
import hashlib
import json
import math
import multiprocessing
import random
import re
import statistics
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
    __package__ = "scripts.atlas.eval"

from .common import DEFAULT_SEED, EVAL_DOCS, REPO, RUNS_DIR, dump_json, stable_int  # noqa: E402
from .kb import parse_sexprs  # noqa: E402
from .tv_policy_report import DEFAULT_SAMPLES, policy_specs  # noqa: E402

for _p in (str(REPO / "pln_chat"),):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from core import atlas_tv  # noqa: E402
from core import tv_policy as tvp  # noqa: E402
from core.atlas_ranker import HUMAN_TRIAL_CATEGORIES, study_id  # noqa: E402

REPORT = EVAL_DOCS / "BACKTEST_REPORT.md"
RESULTS = EVAL_DOCS / "backtest_report.json"
DEFAULT_LABEL = "backtest"
DEFAULT_WORKERS = 6
PARITY_TOL = 1e-9
BOOTSTRAP_DRAWS = 2000
#: the score bins of the agreement tables, the same for every policy: below zero, exactly zero, then (0, 0.001],
#: (0.001, 0.01], (0.01, 0.05], (0.05, 0.1], (0.1, 0.2] and above 0.2. Fixed before any result was seen.
SCORE_BIN_EDGES = (0.001, 0.01, 0.05, 0.1, 0.2)
LABELS = ("benefit", "null", "harm", "mixed")
SEXES = ("M", "F")
ATLAS_DATA = REPO / "data" / "atlas"
HUMAN_EVIDENCE = REPO / "kb/evidence/human_evidence.metta"

NODE_PREFIXES = (("Gene_", "gene"), ("Pathway_", "pathway"), ("Mech_", "mechanism"), ("Biomarker_", "biomarker"),
                 ("Lifestyle_", "lifestyle"))
SPECIAL_NODES = {"AnimalLifespan": "animal lifespan", "Lifespan": "lifespan", "Mortality": "mortality"}
ANIMAL_PATTERN = ("compound", "animal lifespan", "lifespan", "mortality")
#: the trial outcomes drawn from the registry by one rule (docs/atlas_pln/eval/TRIAL_OUTCOMES.md); read with
#: `--trial-outcomes`, never by default
TRIAL_OUTCOMES = ATLAS_DATA / "trial_outcomes.json"
#: the `trial` of a pair-level registry unit (every drawn trial of one compound and disease together)
REGISTRY_PAIR = "registry-pair"
TRIAL_LABELS = ("benefit", "null", "harm")


class BacktestError(RuntimeError):
    """The knowledge base or a stored run cannot be read the way the backtest needs."""


# ── the knowledge base, one atom per line ────────────────────────────────────────

_NUM = r"[-+0-9.eE]+"
_EFFECT = re.compile(rf"^\(Effect (\S+) (\S+) (Pos|Neg) \(stv ({_NUM}) ({_NUM})\)\)\s*(?:;.*)?$")
_SOURCE = re.compile(r'^\(EffectSource (\S+) (\S+) (\S+) "((?:[^"\\]|\\.)*)" (\S+)\)\s*(?:;.*)?$')
_NULL = re.compile(r'^\(HumanNull (\S+) (\S+) "([^"]*)" (\S+)\)\s*(?:;.*)?$')
_EVIDENCE_ID = re.compile(r'^\(EvidenceId (\S+) (\S+) "([^"]*)"\)\s*(?:;.*)?$')
_INHERITANCE = re.compile(r"^\(Inheritance (\S+) (\S+)\)")
_CANDIDATE = re.compile(r"^\(CandidateFor (\S+) (\S+)\)")
_PC_WINDOW = re.compile(r"^\(PCGroupWindow (PC[1-9][0-9]?([MF])) \S+\)")
_CAUSE_OF_DEATH = re.compile(r"^\(PCCauseOfDeath \S+ \S+ (\S+)\)")
_DISEASE_TYPE = re.compile(r"^\(: (\S+) Disease\)")
_TIER = re.compile(rf"^\(=\s*\(\s*evidence-confidence\s+([A-Za-z0-9_\-]+)\s*\)\s*({_NUM})\s*\)")
_DISCOUNT = re.compile(rf"^\(=\s*\(\s*chain-discount\s*\)\s*({_NUM})\s*\)")
_PMID = re.compile(r"PMID:\s*([0-9]+)")
_HEADS = ("(Effect ", "(EffectSource ", "(HumanNull ", "(EvidenceId ")


@dataclass(frozen=True)
class Link:
    """One `Effect` atom and its `EffectSource` sibling."""
    file: str
    line: int                               # 1-based
    src: str
    dst: str
    sign: str
    strength: float
    confidence: float
    kind: Optional[str] = None              # the EffectSource kind (ChEMBLIndication, PubMedRandomizedControlledTrial, ...)
    reference: str = ""
    tier: Optional[str] = None
    source_line: Optional[int] = None

    @property
    def where(self) -> str:
        return f"{self.file}:{self.line}"

    @property
    def pmids(self) -> tuple[str, ...]:
        """The PMIDs its reference cites (`PMID:<n>`), in order of first mention."""
        return tuple(dict.fromkeys(_PMID.findall(self.reference)))


@dataclass(frozen=True)
class Null:
    file: str
    line: int
    compound: str
    disease: str
    pmid: str
    tier: str

    @property
    def where(self) -> str:
        return f"{self.file}:{self.line}"


@dataclass(frozen=True)
class EvidenceRow:
    file: str
    line: int
    src: str
    dst: str
    study: str


def node_kind(node: str) -> Optional[str]:
    """gene, pathway, mechanism, biomarker, lifestyle, animal lifespan, lifespan or mortality by the node's name; None for
    a name that carries no kind (a compound or a disease)."""
    if node in SPECIAL_NODES:
        return SPECIAL_NODES[node]
    for prefix, kind in NODE_PREFIXES:
        if node.startswith(prefix):
            return kind
    return None


class Kb:
    """The atlas stack as the hold-out needs it: every link, null and evidence id with its file and line, the disease
    tree, the pools, the PC groups by sex and the hand-set constants. `paths` is the stack in load order; atoms are
    read from every file, and in the data files (`data_names`) a link atom that is not alone on its line is an error,
    because a line the reader missed is a line the hold-out would leave in."""

    def __init__(self, paths: Sequence[Path], data_names: Sequence[str]) -> None:
        self.paths = [Path(p) for p in paths]
        self.data_names = tuple(data_names)
        self.lines: dict[str, list[str]] = {}
        self.links: list[Link] = []
        self.nulls: list[Null] = []
        self.rows: list[EvidenceRow] = []
        self.children: dict[str, set[str]] = collections.defaultdict(set)
        self.pools: dict[str, set[str]] = collections.defaultdict(set)
        self.pc_groups: dict[str, list[str]] = {sex: [] for sex in SEXES}
        self.causes_of_death: set[str] = set()
        self._typed_diseases: set[str] = set()
        self.tier_confidence: dict[str, float] = {}
        self.chain_discount: Optional[float] = None
        digest = hashlib.sha256()
        for path in self.paths:
            text = path.read_text(encoding="utf-8")
            digest.update(path.name.encode("utf-8") + b"\0" + text.encode("utf-8") + b"\0")
            self._read(path.name, text)
        self.stack_sha256 = digest.hexdigest()
        self._index()

    @classmethod
    def load(cls, data_dir: Optional[Path] = None) -> "Kb":
        """The stack `rank_atlas` loads by default, its data files taken from `data_dir` (default: the repository)."""
        from core import pln_runner
        paths = pln_runner.atlas_stack(data_dir)
        if data_dir is None:
            # Discover once before filtering so the fingerprint includes generated
            # tables and the ranker cannot rediscover an unfiltered original.
            paths = pln_runner.full_kb_paths(paths)
        return cls(paths, pln_runner.ATLAS_DATA_FILES)

    # -- reading
    def _read(self, name: str, text: str) -> None:
        lines = text.split("\n")
        self.lines[name] = lines
        strict = name in self.data_names
        attached: set[int] = set()
        for i, line in enumerate(lines):
            if not line.startswith("("):
                if strict and not line.lstrip().startswith(";") and any(h in line for h in _HEADS):
                    raise BacktestError(f"{name}:{i + 1}: a link atom that does not start its line")
                continue
            m = _EFFECT.match(line)
            if m:
                kind = tier = source_line = None
                reference = ""
                j = i + 1
                while j < len(lines) and (not lines[j].strip() or lines[j].lstrip().startswith(";")):
                    j += 1
                s = _SOURCE.match(lines[j]) if j < len(lines) else None
                if s and (s.group(1), s.group(2)) == (m.group(1), m.group(2)):
                    kind, reference, tier, source_line = s.group(3), s.group(4), s.group(5), j + 1
                    attached.add(j)
                self.links.append(Link(name, i + 1, m.group(1), m.group(2), m.group(3), float(m.group(4)),
                                       float(m.group(5)), kind, reference, tier, source_line))
                continue
            m = _NULL.match(line)
            if m:
                self.nulls.append(Null(name, i + 1, m.group(1), m.group(2), study_id(m.group(3)), m.group(4)))
                continue
            m = _EVIDENCE_ID.match(line)
            if m:
                self.rows.append(EvidenceRow(name, i + 1, m.group(1), m.group(2), m.group(3)))
                continue
            if line.startswith("(EffectSource "):
                if strict and i not in attached:
                    raise BacktestError(f"{name}:{i + 1}: an EffectSource that is not the sibling of the Effect before it")
                continue
            if strict and line.startswith(_HEADS):
                raise BacktestError(f"{name}:{i + 1}: a link atom the backtest cannot read: {line[:80]}")
            m = _INHERITANCE.match(line)
            if m:
                self.children[m.group(2)].add(m.group(1))
                continue
            m = _CANDIDATE.match(line)
            if m:
                self.pools[m.group(1)].add(m.group(2))
                continue
            m = _PC_WINDOW.match(line)
            if m:
                if m.group(1) not in self.pc_groups[m.group(2)]:
                    self.pc_groups[m.group(2)].append(m.group(1))
                continue
            m = _CAUSE_OF_DEATH.match(line)
            if m:
                self.causes_of_death.add(m.group(1))
                continue
            m = _DISEASE_TYPE.match(line)
            if m:
                self._typed_diseases.add(m.group(1))
                continue
            m = _TIER.match(line)
            if m:
                self.tier_confidence[m.group(1)] = float(m.group(2))
                continue
            m = _DISCOUNT.match(line)
            if m:
                self.chain_discount = float(m.group(1))

    def _index(self) -> None:
        by_pair: dict[tuple[str, str], list[Link]] = collections.defaultdict(list)
        for link in self.links:
            by_pair[(link.src, link.dst)].append(link)
        #: each `EvidenceId` row -> the links it names, by the ranker's own rule (`AtlasStep._evidence_units`): the link
        #: joining the pair, and when several do, those whose reference cites the id
        self.row_links: dict[EvidenceRow, tuple[Link, ...]] = {}
        studies: dict[Link, set[str]] = {link: set(link.pmids) for link in self.links}
        for row in self.rows:
            found = by_pair.get((row.src, row.dst), [])
            if len(found) > 1:
                found = [link for link in found if row.study in link.reference]
            self.row_links[row] = tuple(found)
            for link in found:
                studies[link].add(study_id(row.study))
        self._studies = {link: frozenset(ids) for link, ids in studies.items()}
        self.compounds = {c for pool in self.pools.values() for c in pool}
        #: a disease is a name typed `Disease`, a name with a candidate pool, or an Inheritance subtype of one (the
        #: stack's other Inheritance trees, taxa and record types, are not diseases)
        level = self._typed_diseases | set(self.pools)
        self.diseases = set(level)
        while level:
            level = {child for name in level for child in self.children.get(name, ())} - self.diseases
            self.diseases |= level
        clash = sorted(self.compounds & self.diseases)
        if clash:
            raise BacktestError(f"named as a candidate and as a disease: {', '.join(clash[:5])}")

    # -- questions
    def study_ids(self, link: Link) -> frozenset[str]:
        """The studies a link rests on, as the knowledge base states them: its `EvidenceId` strings and the PMIDs its
        reference cites, each normalised as the ranker compares them (`study_id`: a leading "PMID:" dropped)."""
        return self._studies[link]

    def disease_targets(self, disease: str, depth: int = 4) -> list[str]:
        """The disease and its Inheritance subtypes, at most `depth` levels down (the ranker's rule)."""
        out, level = [disease], [disease]
        for _ in range(depth):
            level = sorted({c for x in level for c in self.children.get(x, ())} - set(out))
            out += level
        return out

    def is_compound(self, name: str) -> bool:
        return node_kind(name) is None and name not in self.diseases

    def find_compounds(self, name: str) -> list[str]:
        """Pool members whose symbol starts with `name` (letters and digits only, any case)."""
        key = re.sub(r"[^a-z0-9]", "", name.lower())
        return sorted(c for c in self.compounds if key and re.sub(r"[^a-z0-9]", "", c.lower()).startswith(key))


# ── units ────────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Unit:
    """A (compound, disease) pair with a direct human result in the knowledge base, and the records that label it."""
    compound: str
    disease: str
    links: tuple[Link, ...]
    nulls: tuple[Null, ...]
    #: None when the ranker can be asked about the pair; else why not
    not_runnable: Optional[str] = None
    #: a unit drawn from the registry (`trial_units`): the trial's NCT id (or `REGISTRY_PAIR` for the pair-level unit of
    #: several trials), the label read from the trial, the identifiers hidden with the unit's own studies (NCT ids and
    #: the PMIDs the registry links to the trial), and whether the compound is outside the disease's pool, so that only
    #: an audit request can rank it
    trial: Optional[str] = None
    trial_label: Optional[str] = None
    extra_studies: tuple[str, ...] = ()
    audit: bool = False

    @property
    def key(self) -> str:
        return f"{self.compound}|{self.disease}" + (f"|{self.trial}" if self.trial else "")

    @property
    def label(self) -> str:
        if self.trial:
            return str(self.trial_label)
        return label_of([link.sign for link in self.links], bool(self.nulls))

    @property
    def study_cited(self) -> bool:
        """Whether a record of the unit names an outcome study (a PMID): a null always does; a link does when its
        reference cites one. A link that cites none is an approval with no outcome study recorded. A registry unit is
        an outcome study."""
        return bool(self.trial) or bool(self.nulls) or any(link.pmids for link in self.links)

    @property
    def basis(self) -> str:
        if self.trial:
            return "registry trial" if self.trial != REGISTRY_PAIR else "registry trials of the pair"
        if self.label in ("null", "mixed"):
            return "null study" if self.label == "null" else "records disagree"
        return "outcome study cited" if self.study_cited else "approval only"

    def records(self) -> list[dict]:
        if self.trial:
            return [{"record": "registry trial", "nct": [s for s in self.extra_studies if s.startswith("NCT")],
                     "pmids": [s for s in self.extra_studies if s.isdigit()]}]
        out = [{"record": "link", "sign": link.sign, "tier": link.tier, "source": link.kind, "strength": link.strength,
                "confidence": link.confidence, "at": link.where, "pmids": list(link.pmids)} for link in self.links]
        out += [{"record": "null", "tier": null.tier, "at": null.where, "pmids": [null.pmid]} for null in self.nulls]
        return out


def label_of(signs: Iterable[str], has_null: bool) -> str:
    """benefit (only protective trial links), harm (only harmful ones), null (only nulls), mixed (the records disagree)."""
    signs = set(signs)
    kinds = [name for name, present in (("benefit", "Neg" in signs), ("harm", "Pos" in signs), ("null", has_null)) if present]
    if not kinds:
        raise BacktestError("a unit with no record")
    return kinds[0] if len(kinds) == 1 else "mixed"


def find_units(kb: Kb) -> list[Unit]:
    """Every (compound, disease) pair with a direct `Effect` link of a human-trial tier or a `HumanNull`, by name."""
    pairs: dict[tuple[str, str], tuple[list[Link], list[Null]]] = {}
    for link in kb.links:
        if link.tier in HUMAN_TRIAL_CATEGORIES and link.dst in kb.diseases and kb.is_compound(link.src):
            pairs.setdefault((link.src, link.dst), ([], []))[0].append(link)
    for null in kb.nulls:
        pairs.setdefault((null.compound, null.disease), ([], []))[1].append(null)
    out = []
    for (compound, disease), (links, nulls) in sorted(pairs.items()):
        reason = None
        if disease not in kb.pools:
            reason = f"{disease} has no candidate pool, so the ranker refuses the request"
        elif compound not in kb.pools[disease]:
            reason = f"{compound} is not in the candidate pool of {disease}"
        out.append(Unit(compound, disease, tuple(links), tuple(nulls), reason))
    return out


# ── units drawn from the registry ────────────────────────────────────────────────

def trial_units(kb: Kb, path: Path = TRIAL_OUTCOMES) -> dict:
    """The registry-drawn trial outcomes as units: `units` (one per record: a trial, a compound, a disease and the label
    read from the trial's primary outcome) and `pairs` (one per compound and disease, every drawn trial of the pair
    together: its label is theirs when they agree and `mixed` when they do not, the rule the knowledge base's own units
    follow). A unit's `extra_studies` are the trial's NCT id (both, when it was registered twice) and the PMIDs the
    registry links to it; the hold-out hides
    the links that rest on them. Nothing is added to the knowledge base, and the label is never shown to the ranker."""
    path = Path(path)
    text = path.read_text(encoding="utf-8")
    data = json.loads(text)
    units: list[Unit] = []
    members: dict[tuple[str, str], list[Unit]] = collections.defaultdict(list)
    for record in data.get("records") or ():
        compound, disease, nct, label = (record.get(k) for k in ("compound", "disease", "nct", "label"))
        if label not in TRIAL_LABELS or not re.fullmatch(r"NCT[0-9]{8}", str(nct)):
            raise BacktestError(f"{path.name}: a record the backtest cannot use: {json.dumps(record)[:160]}")
        pmids = sorted({str(p) for p in record.get("pmids") or ()}, key=int)
        reason = None
        if disease not in kb.pools:
            reason = f"{disease} has no candidate pool, so the ranker refuses the request"
        elif compound not in kb.compounds:
            reason = f"{compound} is not a compound of the knowledge base"
        pool = set().union(*(kb.pools.get(target, set()) for target in kb.disease_targets(disease)))
        # a trial registered twice is one record; the hold-out hides the identifiers of both registrations
        others = sorted({str(n) for n in record.get("other_nct") or ()} - {nct})
        unit = Unit(compound, disease, (), (), reason, trial=nct, trial_label=label,
                    extra_studies=(nct, *others, *pmids), audit=reason is None and compound not in pool)
        if any(u.key == unit.key for u in members[(compound, disease)]):
            raise BacktestError(f"{path.name}: {unit.key} is recorded twice")
        units.append(unit)
        members[(compound, disease)].append(unit)
    units.sort(key=lambda u: u.key)
    pairs = []
    for (compound, disease), group in sorted(members.items()):
        labels = sorted({u.label for u in group})
        ids = tuple(dict.fromkeys(s for u in sorted(group, key=lambda u: u.key) for s in u.extra_studies))
        pairs.append(Unit(compound, disease, (), (), group[0].not_runnable, trial=REGISTRY_PAIR,
                          trial_label=labels[0] if len(labels) == 1 else "mixed", extra_studies=ids, audit=group[0].audit))
    return {"units": units, "pairs": pairs, "file": path.name, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "schema": data.get("schema")}


def kb_twin(kb: Kb, kb_units: Sequence[Unit], unit: Unit) -> Optional[Unit]:
    """The knowledge base's own unit of the same compound and disease that already holds this registry unit's trial: one
    of its records cites a PMID the registry links to the trial, or names the trial's NCT id. None when there is none."""
    ids = {study_id(s) for s in unit.extra_studies}
    registry_ids = [s for s in unit.extra_studies if s.startswith("NCT")]
    for other in kb_units:
        if other.trial or (other.compound, other.disease) != (unit.compound, unit.disease):
            continue
        cited = {null.pmid for null in other.nulls}
        for link in other.links:
            cited |= kb.study_ids(link)
        if cited & ids or any(nct in link.reference for link in other.links for nct in registry_ids):
            return other
    return None


def kb_cousins(kb: Kb, kb_units: Sequence[Unit], unit: Unit) -> list[Unit]:
    """The knowledge base's own units of the same compound and ANOTHER disease that hold this registry unit's trial (one
    of their records cites a PMID the registry links to the trial, or names its NCT id). They are not the same unit:
    both stay, and the report lists them."""
    out = []
    for other in kb_units:
        if other.trial or other.compound != unit.compound or other.disease == unit.disease:
            continue
        probe = Unit(unit.compound, other.disease, (), (), trial=unit.trial, trial_label=unit.trial_label,
                     extra_studies=unit.extra_studies)
        if kb_twin(kb, [other], probe) is not None:
            out.append(other)
    return out


# ── the hold-out ─────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class Holdout:
    compound: str
    disease: str
    targets: tuple[str, ...]
    hidden_links: tuple[Link, ...]          # the compound's direct links to the disease or a subtype
    hidden_nulls: tuple[Null, ...]
    studies: tuple[str, ...]                # the studies those records rest on
    same_study: tuple[Link, ...]            # every other link that rests on one of them
    blanked: dict                           # file name -> sorted 1-based line numbers left empty

    def summary(self) -> dict:
        return {"targets": list(self.targets), "studies": list(self.studies),
                "hidden_links": [f"{l.src} -> {l.dst} ({l.sign}, {l.where})" for l in self.hidden_links],
                "hidden_nulls": [f"{n.compound} / {n.disease} (PMID {n.pmid}, {n.where})" for n in self.hidden_nulls],
                "same_study_links": [f"{l.src} -> {l.dst} ({l.sign}, {l.where})" for l in self.same_study],
                "lines_blanked": {name: len(lines) for name, lines in self.blanked.items()}}


def holdout(kb: Kb, compound: str, disease: str, extra_studies: Sequence[str] = ()) -> Holdout:
    """What is hidden for one unit: every direct link from the compound to the disease or a subtype (any tier: each
    would be a direct route of the request), its human nulls there, and every other link of the knowledge base that
    rests on a study one of those records rests on. An `EvidenceId` row goes with the link it names.

    `extra_studies` are further study identifiers to hide with them (a registry unit's trial: its NCT id and the PMIDs
    the registry links to it). A PMID is compared as every other study id is; an NCT id also hides a link whose
    reference names it."""
    targets = kb.disease_targets(disease)
    tset = set(targets)
    hidden_links = [l for l in kb.links if l.src == compound and l.dst in tset]
    hidden_nulls = [n for n in kb.nulls if n.compound == compound and n.disease in tset]
    studies: set[str] = {n.pmid for n in hidden_nulls}
    for link in hidden_links:
        studies |= kb.study_ids(link)
    studies |= {study_id(s) for s in extra_studies}
    registry_ids = [s for s in extra_studies if s.startswith("NCT")]
    hidden = set(hidden_links)
    same_study = [l for l in kb.links if l not in hidden
                  and (kb.study_ids(l) & studies or any(nct in l.reference for nct in registry_ids))]
    removed = hidden | set(same_study)
    blank: dict[str, set[int]] = collections.defaultdict(set)
    for link in removed:
        blank[link.file].add(link.line)
        if link.source_line:
            blank[link.file].add(link.source_line)
    for null in hidden_nulls:
        blank[null.file].add(null.line)
    for row, mapped in kb.row_links.items():
        if mapped and all(link in removed for link in mapped):
            blank[row.file].add(row.line)
    return Holdout(compound, disease, tuple(targets), tuple(hidden_links), tuple(hidden_nulls), tuple(sorted(studies)),
                   tuple(same_study), {name: sorted(lines) for name, lines in sorted(blank.items())})


def filtered_text(kb: Kb, name: str, blanked: Sequence[int]) -> str:
    """The file's text with those lines left empty (the line count, and so every file:line, is unchanged)."""
    drop = set(blanked)
    return "\n".join("" if i + 1 in drop else line for i, line in enumerate(kb.lines[name]))


def write_holdout(kb: Kb, held: Holdout, folder: Path) -> list[Path]:
    """The stack for `rank_atlas(..., kb_files=...)`: a filtered copy in `folder` of each file that loses a line, under
    its own name (the ranker names its blocks by file name), and the repository's own file where nothing changes."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for path in kb.paths:
        if path.name in held.blanked:
            copy = folder / path.name
            copy.write_text(filtered_text(kb, path.name, held.blanked[path.name]), encoding="utf-8")
            out.append(copy)
        else:
            out.append(path)
    return out


# ── one unit through the ranker ──────────────────────────────────────────────────

_EVIDENCE_KEYS = ("from", "to", "sign", "strength", "confidence", "evidence_id", "kind", "source", "tier", "file")
_ANIMAL_NOT_COUNTED = ("only animal lifespan evidence", "its animal lifespan evidence does not enter the score")


def _compact_route(route: dict) -> dict:
    return {"nodes": list(route["nodes"]), "sign": route["sign"], "kind": route.get("kind"), "hops": int(route["hops"]),
            "strength": route["strength"], "confidence": route["confidence"], "stamp": list(route["stamp"]),
            "units": list(route.get("units") or route["stamp"]),
            "evidence": [{k: e.get(k) for k in _EVIDENCE_KEYS} for e in route.get("evidence") or ()]}


def _compact(response: dict, compound: str, studies: Sequence[str]) -> dict:
    """What the backtest keeps of one response: the compound's counted routes with the truth value of every link (what
    `atlas_tv.revalue_item` needs), its animal lifespan block, the engine's own numbers, and the checks on the hold-out."""
    engine = response.get("engine") or {}
    item = next((it for it in response.get("items") or () if it.get("name") == compound), None)
    entry = next((e for e in response.get("not_scored") or () if e.get("name") == compound), None)
    out: dict = {"status": "scored" if item is not None else "not_scored",
                 "targets": list(response.get("disease_targets") or ()),
                 "relevant_mechanisms": list(response.get("relevant_mechanisms") or ()),
                 "relevant_biomarkers": list(response.get("relevant_biomarkers") or ()),
                 "mortality_in_score": bool(engine.get("mortality_in_score")),
                 "discount": engine.get("discount"), "chain_confidence": engine.get("chain_confidence"),
                 "leak": engine.get("leak"), "complete": engine.get("complete"),
                 "warnings": [str(w)[:300] for w in engine.get("warnings") or ()],
                 # a plain request reports how it resolved the name under `candidate_resolution`, an audit request
                 # under `audit.candidates`
                 "resolved_as": [r.get("symbol") for r in response.get("candidate_resolution")
                                 or (response.get("audit") or {}).get("candidates") or ()],
                 "engine_routes": ((engine.get("candidates") or {}).get(compound) or {}).get("routes")}
    source = item if item is not None else (entry or {})
    block = source.get("animal_lifespan") or {}
    animal = [_compact_route(r) for r in block.get("routes") or ()]
    papers = {str(p) for r in block.get("routes") or () for e in r.get("evidence") or () for p in e.get("papers") or ()}
    out["animal"] = {"in_score": bool(block.get("in_score")), "routes": animal}
    out["animal_papers_of_hidden_studies"] = sorted(p for p in papers if study_id(p.replace("PMID_", "PMID:")) in set(studies))
    if item is None:
        out["reason"] = (entry or {}).get("reason") or "the response does not name the compound"
        # the ranker's own two sentences for animal evidence it does not count (atlas_ranker.py, `_no_count_reason`): a
        # compound that is not scored carries no animal block, so this is the only place the response says it
        out["animal_reported_only"] = any(phrase in out["reason"] for phrase in _ANIMAL_NOT_COUNTED)
        out["routes"] = []
        return out
    out.update(score=item["score"], protective=(item.get("protective") or {}).get("value", 0.0),
               harmful=(item.get("harmful") or {}).get("value", 0.0),
               routes=[_compact_route(r) for r in item.get("routes") or ()],
               human_nulls=[n.get("pmid") for n in item.get("human_nulls") or ()],
               dropped_routes=len(item.get("dropped_routes") or ()), section=item.get("section"))
    return out


def run_unit(kb: Kb, unit: Unit, *, data_dir: Optional[Path] = None, drugage_source: Optional[Path] = None,
             settings: Any = None) -> dict:
    """One unit held out and ranked: for each sex that has PC groups, a request for the unit's disease with every PC
    group of that sex and every window, restricted to the unit's compound, on the filtered copy of the stack. Returns the
    stored record: the unit, what was hidden, and per sex the compact response (or the ranker's refusal)."""
    from core import atlas_ranker as ar
    held = holdout(kb, unit.compound, unit.disease, unit.extra_studies)
    record: dict = {"compound": unit.compound, "disease": unit.disease, "stack_sha256": kb.stack_sha256,
                    "holdout": held.summary(), "runs": {}}
    fetcher = None
    if unit.trial:
        record.update(trial=unit.trial, extra_studies=list(unit.extra_studies), audit=unit.audit)
    if unit.audit:
        # a knowledge-base compound outside the disease's pool: an audit request ranks it from what the knowledge base
        # holds, and with the fetcher off nothing is looked up outside
        from core.atlas_sources import Fetcher
        fetcher = Fetcher("off")
    with tempfile.TemporaryDirectory(prefix="atlas-backtest-") as tmp:
        files = write_holdout(kb, held, Path(tmp))
        for sex in SEXES:
            groups = kb.pc_groups.get(sex) or []
            if not groups:
                continue
            request = ar.AtlasRequest(disease=unit.disease, sex=sex, pc_groups=tuple(groups), risk_window=None,
                                      candidates=(unit.compound,), audit=unit.audit)
            try:
                response = ar.rank_atlas(request, kb_files=files, data_dir=data_dir, drugage_source=drugage_source,
                                         settings=settings, fetcher=fetcher)
            except ar.AtlasError as exc:
                record["runs"][sex] = {"status": "error", "error": {"status": exc.status, "code": exc.code,
                                                                    "message": str(exc.message)[:300]}}
                continue
            record["runs"][sex] = _compact(response, unit.compound, held.studies)
    return record


# ── every unit, a few at a time ──────────────────────────────────────────────────

_WORKER: dict = {}


def _worker_init(data_dir: Optional[str], drugage_source: Optional[str], trial_outcomes: Optional[str] = None) -> None:
    kb = Kb.load(Path(data_dir) if data_dir else None)
    units = {u.key: u for u in find_units(kb)}
    if trial_outcomes:
        drawn = trial_units(kb, Path(trial_outcomes))
        units.update({u.key: u for u in drawn["units"] + drawn["pairs"]})
    _WORKER.update(kb=kb, units=units, data_dir=Path(data_dir) if data_dir else None,
                   drugage_source=Path(drugage_source) if drugage_source else None)


def _worker_run(key: str) -> dict:
    return run_unit(_WORKER["kb"], _WORKER["units"][key], data_dir=_WORKER["data_dir"],
                    drugage_source=_WORKER["drugage_source"])


def unit_file(store: Path, unit: Unit) -> Path:
    return Path(store) / (f"{unit.compound}__{unit.disease}" + (f"__{unit.trial}" if unit.trial else "") + ".json")


def run_units(kb: Kb, units: Sequence[Unit], store: Path, *, data_dir: Optional[Path] = None,
              drugage_source: Optional[Path] = None, workers: int = DEFAULT_WORKERS, reuse: bool = False,
              progress: Callable[[str], None] = print, trial_outcomes: Optional[Path] = None) -> dict[str, dict]:
    """{unit key: stored record} for the units, each held out and ranked (`run_unit`), `workers` at a time, and written
    to `store` as it finishes. With `reuse`, a record already in `store` is read instead, and one made from another
    knowledge base is refused."""
    store = Path(store)
    store.mkdir(parents=True, exist_ok=True)
    records: dict[str, dict] = {}
    todo: list[Unit] = []
    for unit in units:
        path = unit_file(store, unit)
        if reuse and path.is_file():
            record = json.loads(path.read_text(encoding="utf-8"))
            if record.get("stack_sha256") != kb.stack_sha256:
                raise BacktestError(f"{path} was made from another knowledge base; run again without --reuse")
            if unit.trial and (record.get("extra_studies") != list(unit.extra_studies) or record.get("audit") != unit.audit):
                raise BacktestError(f"{path} was made from another set of trial outcomes; run again without --reuse")
            records[unit.key] = record
        else:
            todo.append(unit)

    def keep(unit: Unit, record: dict) -> None:
        unit_file(store, unit).write_text(json.dumps(record, ensure_ascii=False, separators=(",", ":")) + "\n",
                                          encoding="utf-8")
        records[unit.key] = record
        done = len(records)
        if done % 50 == 0 or done == len(units):
            progress(f"{done} of {len(units)} units ranked")

    if todo and workers <= 1:
        for unit in todo:
            keep(unit, run_unit(kb, unit, data_dir=data_dir, drugage_source=drugage_source))
    elif todo:
        context = multiprocessing.get_context("spawn")
        args = (str(data_dir) if data_dir else None, str(drugage_source) if drugage_source else None,
                str(trial_outcomes) if trial_outcomes else None)
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers, mp_context=context, initializer=_worker_init,
                                                    initargs=args) as pool:
            for unit, record in zip(todo, pool.map(_worker_run, [u.key for u in todo], chunksize=2)):
                keep(unit, record)
    return {unit.key: records[unit.key] for unit in units}


# ── a unit's routes over its requests, and their value under each policy ─────────

def _route_key(route: dict) -> tuple:
    return (tuple(route["nodes"]), route["sign"], tuple(route["stamp"]))


def _route_identity(route: dict) -> tuple:
    return (tuple(route["nodes"]), route["sign"],
            tuple((e.get("file"), e.get("from"), e.get("to"), e.get("sign")) for e in route["evidence"]))


def merge_runs(record: dict) -> dict:
    """The unit's routes over the requests that were answered (one per sex): the union, each route once. The two requests
    load the same filtered knowledge base, so a link has the same id in both and the evidence units of routes seen by
    different requests can be compared; a route recorded with two different stamps would break that and is an error.
    A sex decides only which mechanisms the PC rows make relevant, so the union is every route some PC row counts."""
    runs = {sex: run for sex, run in record["runs"].items() if run.get("status") != "error"}
    routes: dict[tuple, dict] = {}
    animal: dict[tuple, dict] = {}
    seen: dict[tuple, set] = collections.defaultdict(set)
    stamps: dict[tuple, tuple] = {}
    for sex in SEXES:
        run = runs.get(sex)
        if run is None:
            continue
        for group, into in ((run["routes"], routes), (run["animal"]["routes"], animal)):
            for route in group:
                stamp = tuple(route["stamp"])
                if stamps.setdefault(_route_identity(route), stamp) != stamp:
                    raise BacktestError(f"{record['compound']} / {record['disease']}: the route "
                                        f"{' -> '.join(route['nodes'])} has different link ids in the two requests")
                into.setdefault(_route_key(route), route)
                seen[_route_key(route)].add(sex)
    return {"routes": [routes[k] for k in sorted(routes)], "animal": [animal[k] for k in sorted(animal)],
            "in_score": any(run["animal"]["in_score"] for run in runs.values()),
            "animal_named_only": not animal and any(run.get("animal_reported_only") for run in runs.values()),
            "sexes": sorted(runs), "sex_specific_routes": sum(1 for k in routes if len(seen[k]) < len(runs))}


def _item(compound: str, routes: Sequence[dict], animal: Sequence[dict], in_score: bool) -> dict:
    """An item in the shape `atlas_tv.revalue_item` reads: the routes, no null (it is held out) and no patient."""
    return {"name": compound, "routes": list(routes), "animal_lifespan": {"in_score": bool(in_score), "routes": list(animal)},
            "human_nulls": [], "score": None, "rank": None, "section_rank": None}


def route_pattern(route: dict, diseases: Iterable[str] = ()) -> tuple[str, ...]:
    """The kinds of node along a route: compound first; gene, pathway, mechanism, biomarker, animal lifespan, lifespan
    and mortality by name; the end of a disease route is `disease` (the unit's disease or a subtype of it)."""
    nodes = route["nodes"]
    known = set(diseases)
    kinds = ["compound"]
    for node in nodes[1:-1]:
        kinds.append(node_kind(node) or ("disease" if node in known else "other"))
    kinds.append(node_kind(nodes[-1]) or "disease")
    return tuple(kinds)


def pattern_name(kinds: Sequence[str], counted: bool = True) -> str:
    return " → ".join(kinds) + ("" if counted else " (reported only)")


def _direction(net: float) -> str:
    return "protective" if net > 0 else "harmful" if net < 0 else "undecided"


def unit_patterns(compound: str, merged: dict, legacy: tvp.Policy, diseases: Iterable[str] = ()) -> tuple[dict, dict]:
    """({pattern name: its summary for this unit}, {pattern name: its routes}). A pattern's direction is the sign of the
    score its own routes give under the default read-out: protective above zero, harmful below, undecided at zero. The
    animal lifespan pattern is `counted` when it enters the score (the disease is a cause of death in a PC row) and
    `reported only` otherwise, when the direction is what it would have said."""
    groups: dict[tuple, dict] = {}
    for route in merged["routes"]:
        groups.setdefault((route_pattern(route, diseases), True), {"routes": [], "animal": []})["routes"].append(route)
    for route in merged["animal"]:
        groups.setdefault((route_pattern(route, diseases), bool(merged["in_score"])),
                          {"routes": [], "animal": []})["animal"].append(route)
    summary, detail = {}, {}
    for (kinds, counted), group in sorted(groups.items()):
        net = atlas_tv.revalue_item(_item(compound, group["routes"], group["animal"], True), legacy)["score"]
        name = pattern_name(kinds, counted)
        every = group["routes"] + group["animal"]
        via = None
        if len(kinds) == 3:
            # a two-link pattern: which node it passes, and the direction of the routes through each
            via = {}
            for node in sorted({r["nodes"][1] for r in every}):
                through = [r for r in every if r["nodes"][1] == node]
                via[node] = _direction(atlas_tv.revalue_item(_item(compound, through, [], True), legacy)["score"])
        summary[name] = {"kinds": list(kinds), "counted": counted, "routes": len(every),
                         "signs": sorted({r["sign"] for r in every}), "net": net, "direction": _direction(net),
                         "via": via}
        detail[name] = every
    return summary, detail


def value_unit(unit: Unit, record: dict, policies: dict, legacy: tvp.Policy, diseases: Iterable[str] = ()) -> tuple[dict, dict, dict]:
    """(row, pattern routes, checks) for one unit: its label, what was left after the hold-out, the score and both sides
    under each policy (zero when no route is left in the score), its route patterns, and the checks on its runs."""
    row: dict = {"unit": unit.key, "compound": unit.compound, "disease": unit.disease, "label": unit.label,
                 "basis": unit.basis, "study_cited": unit.study_cited, "pmids": sorted({p for r in unit.records() for p in r["pmids"]}, key=int)}
    if unit.trial:
        row.update(trial=unit.trial, audit=unit.audit)
    checks = {"errors": [], "direct_routes_left": 0, "nulls_left": 0, "dropped_routes": 0, "targets_differ": 0,
              "unresolved": 0, "evidence_id_warnings": 0, "animal_papers_of_hidden_studies": 0, "parity": 0.0,
              "requests": 0, "sex_specific_routes": 0}
    targets = set(record["holdout"]["targets"])
    for sex, run in sorted(record["runs"].items()):
        checks["requests"] += 1
        if run.get("status") == "error":
            checks["errors"].append({"unit": unit.key, "sex": sex, **run["error"]})
            continue
        checks["direct_routes_left"] += sum(1 for r in run["routes"] if r["hops"] == 1 or r.get("kind") == "direct")
        checks["nulls_left"] += len(run.get("human_nulls") or ())
        checks["dropped_routes"] += int(run.get("dropped_routes") or 0)
        checks["targets_differ"] += int(set(run["targets"]) != targets)
        checks["unresolved"] += int(run.get("resolved_as") != [unit.compound])
        checks["evidence_id_warnings"] += sum(1 for w in run.get("warnings") or () if "EvidenceId" in w)
        checks["animal_papers_of_hidden_studies"] += len(run.get("animal_papers_of_hidden_studies") or ())
        if run["status"] == "scored":
            # the check row: the Python read-out with the legacy policy against the engine's own numbers for this request
            mine = atlas_tv.revalue_item(_item(unit.compound, run["routes"], run["animal"]["routes"],
                                               run["animal"]["in_score"]), legacy)
            sides = [(mine[s] or {}).get("value", 0.0) - run[s] for s in ("protective", "harmful")]
            checks["parity"] = max(checks["parity"], abs(mine["score"] - run["score"]), *(abs(d) for d in sides))
    if len(checks["errors"]) == len(record["runs"]):
        row.update(status="error", routes=0, animal_routes=0, patterns={}, scores={})
        return row, {}, checks
    merged = merge_runs(record)
    checks["sex_specific_routes"] = merged["sex_specific_routes"]
    in_score = merged["routes"] + (merged["animal"] if merged["in_score"] else [])
    row.update(status="route" if in_score else "no_route", routes=len(merged["routes"]),
               animal_routes=len(merged["animal"]), animal_in_score=bool(merged["animal"]) and merged["in_score"],
               animal_named_only=merged["animal_named_only"])
    item = _item(unit.compound, merged["routes"], merged["animal"], merged["in_score"])
    scores: dict = {}
    for pid, policy in policies.items():
        if not in_score:
            scores[pid] = {"score": 0.0, "protective": 0.0, "harmful": 0.0, "protective_strength": None,
                           "protective_confidence": None}
            continue
        block = atlas_tv.revalue_item(item, policy)
        protective, harmful = block["protective"] or {}, block["harmful"] or {}
        scores[pid] = {"score": block["score"], "protective": protective.get("value", 0.0),
                       "harmful": harmful.get("value", 0.0), "protective_strength": protective.get("strength"),
                       "protective_confidence": protective.get("confidence")}
        if "score_range" in block:
            scores[pid]["score_range"] = block["score_range"]
    row["scores"] = scores
    row["patterns"], detail = unit_patterns(unit.compound, merged, legacy, diseases)
    return row, detail, checks


# ── the figures ──────────────────────────────────────────────────────────────────

def auc(positives: Sequence[float], negatives: Sequence[float]) -> Optional[float]:
    """The chance that a positive scores above a negative, a tie counting one half (the Mann-Whitney statistic over the
    number of pairs). None when either side is empty."""
    if not positives or not negatives:
        return None
    # counted against the sorted negatives; the sum is of whole and half pairs, so it is exact in any order
    ordered = sorted(negatives)
    total = 0.0
    for x in positives:
        below = bisect.bisect_left(ordered, x)
        total += below + 0.5 * (bisect.bisect_right(ordered, x) - below)
    return total / (len(positives) * len(negatives))


def wilson(k: int, n: int, z: float = 1.959963984540054) -> Optional[list]:
    """The Wilson 95% interval of k successes in n."""
    if not n:
        return None
    p, zz = k / n, z * z
    centre = (p + zz / (2 * n)) / (1 + zz / n)
    half = z * math.sqrt(p * (1 - p) / n + zz / (4 * n * n)) / (1 + zz / n)
    return [max(0.0, centre - half), min(1.0, centre + half)]


def _quantile(ordered: Sequence[float], q: float) -> float:
    position = q * (len(ordered) - 1)
    low = int(math.floor(position))
    high = min(low + 1, len(ordered) - 1)
    return ordered[low] + (ordered[high] - ordered[low]) * (position - low)


def bootstrap_interval(rows: Sequence[Any], statistic: Callable[[Sequence[Any]], Optional[float]], *,
                       cluster: Callable[[Any], str], draws: int = BOOTSTRAP_DRAWS, seed: int = DEFAULT_SEED) -> dict:
    """A percentile 95% interval of `statistic` over `draws` resamples of whole clusters (all the rows of one compound
    go in or out together, as many times as the compound is drawn). A resample on which the statistic is undefined (no
    row of one class) is counted and left out."""
    by: dict[str, list] = collections.defaultdict(list)
    for row in rows:
        by[cluster(row)].append(row)
    names = sorted(by)
    rng = random.Random(seed)
    values, undefined = [], 0
    for _ in range(draws if names else 0):
        value = statistic([row for name in rng.choices(names, k=len(names)) for row in by[name]])
        if value is None:
            undefined += 1
        else:
            values.append(value)
    values.sort()
    return {"low": _quantile(values, 0.025) if values else None, "high": _quantile(values, 0.975) if values else None,
            "draws": draws, "undefined_draws": undefined, "clusters": len(names)}


def score_bin(score: float) -> int:
    """The index of the score's bin in `score_bin_labels()`."""
    if score < 0:
        return 0
    if score == 0:
        return 1
    for i, edge in enumerate(SCORE_BIN_EDGES):
        if score <= edge:
            return 2 + i
    return 2 + len(SCORE_BIN_EDGES)


def score_bin_labels() -> list[str]:
    edges = (0,) + SCORE_BIN_EDGES
    return ["below 0", "0"] + [f"({edges[i]:g}, {edges[i + 1]:g}]" for i in range(len(SCORE_BIN_EDGES))] + \
           [f"above {SCORE_BIN_EDGES[-1]:g}"]


def agrees(label: str, score: float) -> bool:
    """Whether the sign of a score is the direction the trial found: above zero and benefit, or below zero and harm. A
    null trial found no direction, so no nonzero score agrees with it, and a score of zero says nothing."""
    return (score > 0 and label == "benefit") or (score < 0 and label == "harm")


_COMPARISONS = (
    ("route_left", "units with a route left: benefit against null and harm"),
    ("all_units", "every unit, one with no route left scored 0"),
    ("route_left_outcome_cited", "units with a route left, benefit labels that cite an outcome study only"),
    ("route_left_mixed_as_null", "units with a route left, the mixed units counted with the nulls"),
    ("route_left_benefit_vs_null", "units with a route left: benefit against null"),
    ("route_left_benefit_vs_harm", "units with a route left: benefit against harm"),
)


def _classes(rows: Sequence[dict], comparison: str) -> list[tuple[dict, bool]]:
    """(row, is it of the positive class) for the rows the comparison uses."""
    out = []
    for row in rows:
        if row["status"] == "error" or (comparison != "all_units" and row["status"] != "route"):
            continue
        label = row["label"]
        if label == "benefit":
            if comparison == "route_left_outcome_cited" and not row["study_cited"]:
                continue
            out.append((row, True))
        elif label == "null" and comparison != "route_left_benefit_vs_harm":
            out.append((row, False))
        elif label == "harm" and comparison != "route_left_benefit_vs_null":
            out.append((row, False))
        elif label == "mixed" and comparison == "route_left_mixed_as_null":
            out.append((row, False))
    return out


def summarise_policy(rows: Sequence[dict], pid: str, draws: int = BOOTSTRAP_DRAWS) -> dict:
    """One policy against the labels: the AUC of each comparison with its interval, the agreement table by score bin, the
    scores of the two classes, and the stated protective strength beside the observed share of benefit."""
    def score(row: dict) -> float:
        return row["scores"][pid]["score"]

    out: dict = {"comparisons": {}}
    for name, text in _COMPARISONS:
        used = [(score(row), positive, row["compound"]) for row, positive in _classes(rows, name)]

        def statistic(sample: Sequence[tuple]) -> Optional[float]:
            return auc([s for s, positive, _ in sample if positive], [s for s, positive, _ in sample if not positive])

        entry = {"what": text, "auc": statistic(used), "benefit": sum(1 for _, positive, _c in used if positive),
                 "other": sum(1 for _, positive, _c in used if not positive),
                 "other_compounds": len({c for _, positive, c in used if not positive})}
        entry["interval"] = (bootstrap_interval(used, statistic, cluster=lambda t: t[2], draws=draws,
                                                seed=stable_int(DEFAULT_SEED, "backtest", pid, name))
                             if entry["auc"] is not None else None)
        out["comparisons"][name] = entry
    scored = [row for row in rows if row["status"] == "route"]
    benefit = [score(row) for row in scored if row["label"] == "benefit"]
    other = [score(row) for row in scored if row["label"] in ("null", "harm")]
    out["benefit_scores"] = {"n": len(benefit), "above_zero": sum(1 for s in benefit if s > 0),
                             "median": statistics.median(benefit) if benefit else None}
    out["other_scores"] = {"n": len(other), "above_zero": sum(1 for s in other if s > 0),
                           "median": statistics.median(other) if other else None}
    labelled = [row for row in scored if row["label"] in ("benefit", "null", "harm")]
    agreeing = sum(1 for row in labelled if agrees(row["label"], score(row)))
    out["sign_agreement"] = {"n": len(labelled), "agree": agreeing, "share": agreeing / len(labelled) if labelled else None,
                             "interval": wilson(agreeing, len(labelled))}
    bins = []
    for index, text in enumerate(score_bin_labels()):
        inside = [row for row in rows if row["status"] != "error" and score_bin(score(row)) == index]
        counts = {label: sum(1 for row in inside if row["label"] == label) for label in LABELS}
        n = counts["benefit"] + counts["null"] + counts["harm"]
        agree = sum(1 for row in inside if agrees(row["label"], score(row)))
        strengths = [row["scores"][pid]["protective_strength"] for row in inside
                     if row["scores"][pid]["protective_strength"] is not None]
        bins.append({"bin": text, "units": len(inside), **counts, "agree": agree, "agree_share": agree / n if n else None,
                     "interval": wilson(agree, n),
                     "protective_strength_mean": statistics.fmean(strengths) if strengths else None})
    out["bins"] = bins
    stated = [row for row in labelled if row["scores"][pid]["protective_strength"] is not None]
    hits = sum(1 for row in stated if row["label"] == "benefit")
    out["calibration"] = {
        "n": len(stated), "benefit": hits, "observed_benefit_share": hits / len(stated) if stated else None,
        "interval": wilson(hits, len(stated)),
        "protective_strength_mean": statistics.fmean(row["scores"][pid]["protective_strength"] for row in stated) if stated else None,
        "protective_confidence_mean": statistics.fmean(row["scores"][pid]["protective_confidence"] for row in stated) if stated else None}
    return out


def policy_differences(rows: Sequence[dict], policy_ids: Sequence[str], draws: int = BOOTSTRAP_DRAWS) -> list[dict]:
    """For every two policies: the difference between their AUCs (the first minus the second) on the units with a route
    left, benefit against null and harm, with a percentile interval over the SAME resamples of whole compounds for both.
    Two rule sets are told apart when that interval excludes 0."""
    used = _classes(rows, "route_left")
    out = []
    for i, first in enumerate(policy_ids):
        for second in policy_ids[i + 1:]:
            sample = [(row["scores"][first]["score"], row["scores"][second]["score"], positive, row["compound"])
                      for row, positive in used]

            def statistic(chosen: Sequence[tuple]) -> Optional[float]:
                a = auc([x for x, _, positive, _c in chosen if positive], [x for x, _, positive, _c in chosen if not positive])
                b = auc([y for _, y, positive, _c in chosen if positive], [y for _, y, positive, _c in chosen if not positive])
                return None if a is None or b is None else a - b

            value = statistic(sample)
            interval = (bootstrap_interval(sample, statistic, cluster=lambda t: t[3], draws=draws,
                                           seed=stable_int(DEFAULT_SEED, "backtest-difference", first, second))
                        if value is not None else None)
            apart = bool(interval and interval["low"] is not None and (interval["low"] > 0 or interval["high"] < 0))
            out.append({"first": first, "second": second, "difference": value, "interval": interval, "told_apart": apart})
    return out


def _hand_set(routes: Sequence[dict], discount: float, kinds: Sequence[str] = ()) -> dict:
    """What the default rule set gives the routes of one pattern: the median route truth value, the per-hop discount in
    it, and, hop by hop, where the link truth values come from (source and tier, with the median strength and confidence)."""
    hops = int(routes[0]["hops"])
    factor = discount ** (hops - 1)
    links = []
    for position in range(hops):
        groups: dict[tuple, list] = collections.defaultdict(list)
        for route in routes:
            e = route["evidence"][position]
            groups[(e.get("source") or e.get("kind") or "not sourced", e.get("tier"))].append(e)
        joins = f"{kinds[position]} → {kinds[position + 1]}" if len(kinds) == hops + 1 else None
        for (source, tier), found in sorted(groups.items(), key=lambda kv: (-len(kv[1]), str(kv[0]))):
            links.append({"hop": position + 1, "joins": joins, "source": source, "tier": tier,
                          "share": len(found) / len(routes),
                          "strength_median": statistics.median(e["strength"] for e in found),
                          "confidence_median": statistics.median(e["confidence"] for e in found)})
    return {"hops": hops, "routes": len(routes), "strength_median": statistics.median(r["strength"] for r in routes),
            "confidence_median": statistics.median(r["confidence"] for r in routes),
            "value_median": statistics.median(r["strength"] * r["confidence"] for r in routes),
            "hop_discount_factor": factor,
            "confidence_before_discount_median": statistics.median(r["confidence"] / factor for r in routes),
            "links": links}


#: (the direction a pattern pointed, the label) pairs that count as pointing the way the trial went
_HITS = (("protective", "benefit"), ("harmful", "harm"))


def summarise_patterns(rows: Sequence[dict], pattern_routes: dict, discount: float, total_units: int) -> list[dict]:
    """Per route pattern: in how many held-out units a route of the pattern was left, which way it pointed, and in how
    many it pointed the way the trial went (protective and benefit, or harmful and harm; a null trial went no way, so a
    pattern that points anywhere misses it). The share of hits is the strength the pattern measured on these units; the
    count gives its confidence by c = n / (n + k). Beside it: the share of benefit labels among the same units (what
    calling every one protective would score) and the hand-set truth value the default rule set gives the pattern."""
    names = sorted({name for row in rows for name in row.get("patterns") or {}})
    out = []
    for name in names:
        having = [row for row in rows if name in (row.get("patterns") or {})]
        labelled = [row for row in having if row["label"] in ("benefit", "null", "harm")]
        direction = collections.Counter(row["patterns"][name]["direction"] for row in labelled)
        hits = sum(1 for row in labelled if (row["patterns"][name]["direction"], row["label"]) in _HITS)
        other = [row for row in labelled if row["label"] != "benefit"]
        cited = [row for row in labelled if row["study_cited"]]
        cited_hits = sum(1 for row in cited if (row["patterns"][name]["direction"], row["label"]) in _HITS)
        n = len(labelled)
        first = having[0]["patterns"][name]
        by_node = []
        for node in sorted({node for row in having for node in row["patterns"][name].get("via") or {}}):
            through = [row for row in having if node in (row["patterns"][name].get("via") or {})]
            graded = [row for row in through if row["label"] in ("benefit", "null", "harm")]
            node_hits = sum(1 for row in graded if (row["patterns"][name]["via"][node], row["label"]) in _HITS)
            by_node.append({"node": node, "units": len(through), "labelled": len(graded),
                            "by_label": {label: sum(1 for row in through if row["label"] == label) for label in LABELS},
                            "hits": node_hits, "hit_share": node_hits / len(graded) if graded else None,
                            "interval": wilson(node_hits, len(graded))})
        by_node.sort(key=lambda e: (-e["units"], e["node"]))
        out.append({
            "pattern": name, "kinds": first["kinds"], "counted": first["counted"],
            "units": len(having), "share_of_units": len(having) / total_units if total_units else None,
            "labelled": n, "by_label": {label: sum(1 for row in having if row["label"] == label) for label in LABELS},
            "direction": {d: direction.get(d, 0) for d in ("protective", "harmful", "undecided")},
            "both_signs": sum(1 for row in labelled if len(row["patterns"][name]["signs"]) > 1),
            "hits": hits, "hit_share": hits / n if n else None, "interval": wilson(hits, n),
            "hits_share_of_all_units": hits / total_units if total_units else None,
            "benefit_share": sum(1 for row in labelled if row["label"] == "benefit") / n if n else None,
            "other": len(other),
            "other_called_protective": sum(1 for row in other if row["patterns"][name]["direction"] == "protective"),
            "outcome_cited": {"n": len(cited), "hits": cited_hits, "hit_share": cited_hits / len(cited) if cited else None,
                              "interval": wilson(cited_hits, len(cited))},
            "confidence_of_count": {"k=1": tvp.count_to_confidence(n, 1.0) if n else None,
                                    f"k={tvp.BETA_VARIANCE_K:g}": tvp.count_to_confidence(n, tvp.BETA_VARIANCE_K) if n else None},
            "hand_set": _hand_set(pattern_routes[name], discount, first["kinds"]) if pattern_routes.get(name) else None,
            "by_node": by_node,
        })
    out.sort(key=lambda p: (-p["units"], p["pattern"]))
    return out


def list_other_units(rows: Sequence[dict], policy_ids: Sequence[str]) -> list[dict]:
    """Every unit that is not a plain benefit, one by one: what was left for it, its score under each policy, and the
    share of the benefit units with a route left that score below it (a tie counting one half)."""
    scored_benefit = [row for row in rows if row["status"] == "route" and row["label"] == "benefit"]
    out = []
    for row in rows:
        if row["label"] == "benefit" or row["status"] == "error":
            continue
        entry = {"unit": row["unit"], "compound": row["compound"], "disease": row["disease"], "label": row["label"],
                 "pmids": row["pmids"], "status": row["status"],
                 "patterns": {name: p["direction"] for name, p in (row.get("patterns") or {}).items()},
                 "via": {name: sorted(p["via"]) for name, p in (row.get("patterns") or {}).items() if p.get("via")},
                 "animal_named_only": bool(row.get("animal_named_only")), "scores": {}}
        for pid in policy_ids:
            score = row["scores"][pid]["score"]
            below = None
            if row["status"] == "route" and scored_benefit:
                below = sum(1.0 if b["scores"][pid]["score"] < score else 0.5 if b["scores"][pid]["score"] == score else 0.0
                            for b in scored_benefit) / len(scored_benefit)
            entry["scores"][pid] = {"score": score, "benefit_units_below": below}
        out.append(entry)
    order = {label: i for i, label in enumerate(("null", "harm", "mixed"))}
    out.sort(key=lambda e: (order[e["label"]], e["unit"]))
    return out


# ── candidate negatives: failed trials the repository's source notes name ────────

#: Trials that the repository's free-text source notes describe as failed. They were chosen by reading the notes on
#: 2026-12-12, not by a text rule, so a note written later is not picked up. Each entry only says where the note is; the
#: wording and every figure in the report are the note's own, and an entry is dropped (and listed as missing) when the
#: text found there no longer names the compound, the trial and the outcome area.
NOTE_POINTERS = (
    {"file": "outcomes_risks.json", "section": "not_curated", "where": {"text": "23992602"}, "field": None,
     "compound": "alogliptin", "trial": "EXAMINE", "disease": "CardiovascularDisease", "mention": "coronary", "pmid": "23992602"},
    {"file": "pathways.json", "section": "refused_links", "where": {"to": "CongestiveHeartFailure", "pmids": "12796126"},
     "field": "reason", "compound": "infliximab", "trial": "ATTACH", "disease": "CongestiveHeartFailure",
     "mention": "heart failure", "pmid": "12796126"},
    {"file": "pathways.json", "section": "refused_links", "where": {"to": "DiabetesMellitus", "pmids": "29544870"},
     "field": "reason", "compound": "canakinumab", "trial": "CANTOS", "disease": "DiabetesMellitus", "mention": "diabetes",
     "pmid": "29544870"},
    {"file": "pathways.json", "section": "refused_links", "where": {"to": "Hypertension", "pmids": "31884854"},
     "field": "reason", "compound": "canakinumab", "trial": "CANTOS", "disease": "Hypertension", "mention": "hypertension",
     "pmid": "31884854"},
    {"file": "layers_risks.json", "section": "drug_effects", "where": {"pmid": "27981757"}, "field": "note",
     "compound": "exenatide", "trial": "EXSCEL", "disease": "CardiovascularDisease", "mention": "cardiovascular", "pmid": None},
    {"file": "layers_risks.json", "section": "drug_effects", "where": {"pmid": "17443551"}, "field": "note",
     "compound": "nateglinide", "trial": "NAVIGATOR", "disease": "CardiovascularDisease", "mention": "cardiovascular",
     "pmid": None},
)
_NOTE_CHARS = 700


def _spans_one(interval: Any) -> bool:
    return (isinstance(interval, (list, tuple)) and len(interval) == 2
            and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in interval)
            and interval[0] <= 1.0 <= interval[1])


def _trim(text: Any, limit: int = _NOTE_CHARS) -> str:
    text = " ".join(str(text or "").split())
    return text if len(text) <= limit else text[:limit].rstrip() + " …"


def _load_json(path: Path) -> Optional[dict]:
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _matches(record: Any, where: dict) -> bool:
    if isinstance(record, str):
        return all(str(v) in record for v in where.values())
    if not isinstance(record, dict):
        return False
    for key, wanted in where.items():
        have = record.get(key)
        if isinstance(have, (list, tuple)):
            if wanted not in have:
                return False
        elif have != wanted:
            return False
    return True


def candidate_negatives(kb: Kb, rows: Sequence[dict], atlas_data: Path = ATLAS_DATA,
                        human_evidence: Path = HUMAN_EVIDENCE) -> dict:
    """Trials that the repository's own snapshots and source notes describe as null, failed or harmful, and that the
    knowledge base does not hold as a `HumanNull` (or a harm link) for that compound and disease. Nothing is looked up
    and no result is typed in here: each entry says where the statement is and repeats it.

    Found three ways: by rule over structured records (an approval kept at the strength floor whose recorded interval
    includes 1; a human-evidence record with a null or harm result that was not made a link), by rule over the knowledge
    base (a null filed at a parent disease, which a request for a subtype does not see), and by `NOTE_POINTERS` into
    free-text notes."""
    atlas_data = Path(atlas_data)
    unit_rows = {row["unit"]: row for row in rows}
    entries: list[dict] = []
    missing: list[str] = []
    already: list[str] = []

    def add(compound: Any, diseases: Sequence[Optional[str]], **entry: Any) -> None:
        compound = str(compound)
        diseases = sorted({d for d in diseases if d})
        symbols = [compound] if compound in kb.compounds else kb.find_compounds(compound)
        pools = sorted({d for s in symbols for d, pool in kb.pools.items() if s in pool})
        now = []
        for symbol in symbols:
            for disease in diseases:
                row = unit_rows.get(f"{symbol}|{disease}")
                if row is not None:
                    now.append({"unit": row["unit"], "label": row["label"], "basis": row["basis"], "status": row["status"],
                                "legacy_score": (row.get("scores") or {}).get("legacy", {}).get("score")})
        if now and len(now) == len(symbols) * len(diseases) and all(u["label"] != "benefit" for u in now):
            already.append(f"{compound} / {', '.join(diseases)}")        # the knowledge base holds the null or the harm
            return
        entries.append({"compound": compound, "diseases": diseases, **entry, "kb_symbols": symbols, "pools": pools,
                        "in_pool_of": [d for d in diseases if d in pools], "kb_units": now})

    cvd = _load_json(atlas_data / "compounds_cvd.json")
    if cvd is None:
        missing.append("data/atlas/compounds_cvd.json could not be read")
    else:
        disease = cvd.get("disease") if isinstance(cvd.get("disease"), str) else None
        for record in (cvd.get("outcome_effects") or {}).get("records") or ():
            if record.get("use") == "indication_floor" and _spans_one(record.get("ci95")):
                add(record.get("compound"), [disease], trial=record.get("trial"), pmid=record.get("pmid"),
                    found_by="rule: an approval kept at the strength floor whose recorded interval includes 1",
                    source="data/atlas/compounds_cvd.json, outcome_effects.records",
                    stated={"ratio": record.get("hr"), "interval": record.get("ci95"), "endpoint": record.get("endpoint"),
                            "endpoint_role": record.get("endpoint_role")},
                    note=_trim(record.get("why")))
        for record in cvd.get("human_evidence") or ():
            if record.get("result") in ("ReportedNull", "ReportedHarm") and record.get("use") != "link":
                add(record.get("compound"), [disease], trial=None, pmid=record.get("pmid"),
                    found_by=f"rule: a human-evidence record with result {record.get('result')} that was not made a link "
                             f"(use: {record.get('use')})",
                    source="data/atlas/compounds_cvd.json, human_evidence",
                    stated={"ratio": record.get("hr"), "interval": record.get("ci95"), "endpoint": record.get("outcome"),
                            "endpoint_role": record.get("endpoint_role")},
                    note=_trim(record.get("why")))
    risks = _load_json(atlas_data / "outcomes_risks.json")
    if risks is None:
        missing.append("data/atlas/outcomes_risks.json could not be read")
    else:
        for record in risks.get("records") or ():
            floor = record.get("use") == "indication_floor" and _spans_one(record.get("ci95"))
            unused = record.get("direction") in ("null", "harm") and record.get("use") != "link"
            if floor or unused:
                add(record.get("compound"), list(record.get("diseases") or ()), trial=record.get("trial"),
                    pmid=record.get("pmid"),
                    found_by=("rule: an approval kept at the strength floor whose recorded interval includes 1" if floor
                              else f"rule: a {record.get('direction')} record that was not made a link"),
                    source="data/atlas/outcomes_risks.json, records",
                    stated={"ratio": record.get("hr"), "interval": record.get("ci95"), "endpoint": record.get("endpoint"),
                            "endpoint_role": record.get("endpoint_role")},
                    note=_trim(record.get("why")))
    loaded: dict[str, Optional[dict]] = {"outcomes_risks.json": risks}
    for pointer in NOTE_POINTERS:
        name = pointer["file"]
        if name not in loaded:
            loaded[name] = _load_json(atlas_data / name)
        where = f"data/atlas/{name}, {pointer['section']}"
        found = [r for r in (loaded[name] or {}).get(pointer["section"]) or () if _matches(r, pointer["where"])]
        texts = sorted({r if isinstance(r, str) else str(r.get(pointer["field"]) or "") for r in found})
        words = (pointer["compound"], pointer["trial"], pointer["mention"])
        naming = [text for text in texts if all(word.lower() in text.lower() for word in words)]
        if len(naming) != 1:
            missing.append(f"{where}: no single note there names {', '.join(words)} any more")
            continue
        add(pointer["compound"], [pointer["disease"]], trial=pointer["trial"], pmid=pointer["pmid"],
            found_by="pointer: a free-text source note, chosen by reading", source=where, stated=None,
            note=_trim(naming[0]))
    # a null at a parent disease that a request for a subtype does not see
    for null in sorted(kb.nulls, key=lambda n: (n.compound, n.disease, n.pmid)):
        unseen = [t for t in kb.disease_targets(null.disease)[1:]
                  if null.compound in kb.pools.get(t, ())
                  and not any(n.compound == null.compound and n.disease == t and n.pmid == null.pmid for n in kb.nulls)]
        if unseen:
            add(null.compound, unseen, trial=None, pmid=null.pmid,
                found_by="rule: a HumanNull at a parent disease; the compound is a candidate for these subtypes, and a "
                         "request for a subtype does not see the null",
                source=null.where, stated=None,
                note=f"(HumanNull {null.compound} {null.disease} \"{null.pmid}\" {null.tier}); whether the trial's "
                     f"endpoint covers a subtype is for a curator to decide")
    # the study records of human_evidence.metta
    try:
        records = [x for x in parse_sexprs(Path(human_evidence).read_text(encoding="utf-8"))
                   if isinstance(x, list) and len(x) >= 4 and x[0] == "HumanEvidence"]
    except (OSError, ValueError):
        records = []
        missing.append(f"{Path(human_evidence).name} could not be read")
    for record in records:
        fields = {str(f[0]): f[1] for f in record[4:] if isinstance(f, list) and len(f) == 2}
        if fields.get("result") in ("ReportedNull", "ReportedHarm") and str(record[2]) in kb.compounds:
            outcome = str(record[3])
            add(str(record[2]), [outcome] if outcome in kb.diseases else [], trial=str(record[1]),
                pmid=str(fields.get("pmid") or "") or None,
                found_by=f"rule: a study record with result {fields['result']} whose compound is in a candidate pool",
                source=f"{Path(human_evidence).name}, HumanEvidence {record[1]}", stated=None,
                note=_trim(f"outcome {outcome}"
                           + ("" if outcome in kb.diseases else " (not a risk-area disease of the atlas)")
                           + f"; design {fields.get('design')}, n {fields.get('n')}; found: {fields.get('found')}"))
    return {"entries": entries, "missing": missing, "already_recorded": already,
            "method": "structured records by rule; free-text notes by NOTE_POINTERS (chosen by reading on 2026-12-12)"}


#: the sentence with which data/atlas/outcomes_risks.json marks a null or harm record that was added because the biomarker
#: layer had given the compound a surrogate route (its `why` field begins with it)
SELECTION_MARKER = "added 2026-12-06 with the per-area biomarker layer"


def selection_records(atlas_data: Path = ATLAS_DATA) -> list[dict]:
    """The null and harm records of the outcome snapshot whose own `why` says they were added because a surrogate route
    existed: the part of the negative set that was chosen by looking at what the routes got wrong."""
    risks = _load_json(Path(atlas_data) / "outcomes_risks.json") or {}
    return [{"compound": r.get("compound"), "diseases": list(r.get("diseases") or ()), "pmid": r.get("pmid"),
             "direction": r.get("direction"), "trial": r.get("trial")}
            for r in risks.get("records") or ()
            if r.get("direction") in ("null", "harm") and str(r.get("why") or "").startswith(SELECTION_MARKER)]


# ── the whole run ────────────────────────────────────────────────────────────────

_CHECKS_ZERO = ("direct_routes_left", "nulls_left", "dropped_routes", "targets_differ", "unresolved",
                "evidence_id_warnings", "animal_papers_of_hidden_studies")


def _count(values: Iterable[Any]) -> dict:
    counter = collections.Counter(values)
    return {key: counter[key] for key in sorted(counter, key=str)}


def analyse(kb: Kb, units: Sequence[Unit], records: dict, *, samples: int = DEFAULT_SAMPLES,
            draws: int = BOOTSTRAP_DRAWS, valued: Optional[dict] = None) -> dict:
    """Everything the report states, from the stored runs: the class balance, what each hold-out removed and left, the
    checks, each policy against the labels, the route patterns and the units that are not a plain benefit."""
    ranked = [unit for unit in units if unit.key in records]
    answered = [run for unit in ranked for run in records[unit.key]["runs"].values() if run.get("status") != "error"]
    # the engine reads `(chain-discount)` only when a candidate has a link to chain, and reports 0.0 otherwise
    discounts = {run.get("discount") for run in answered if run.get("discount")}
    if len(discounts) > 1:
        raise BacktestError(f"the stored runs were made with different chain discounts: {sorted(map(str, discounts))}")
    native = any(run.get("chain_confidence") == "native" for run in answered)
    discount = 1.0 if native else (next(iter(discounts), None) or kb.chain_discount or tvp.LEGACY_HOP_DISCOUNT)
    leak = next((run.get("leak") for run in answered if run.get("leak")), None)
    specs = policy_specs(samples)
    legacy = tvp.get_policy("legacy", hop_discount=discount)
    policies: dict = {"legacy": legacy}
    policies.update({spec["id"]: spec["policy"] for spec in specs})

    rows: list[dict] = []
    pattern_routes: dict[str, list] = collections.defaultdict(list)
    checks: dict = {key: 0 for key in _CHECKS_ZERO}
    checks.update(requests=0, errors=[], sex_specific_routes=0)
    parity = 0.0
    held_stats = {"links_hidden": 0, "nulls_hidden": 0, "same_study_links": 0, "units_with_same_study_links": 0,
                  "same_study_links_of_another_compound": 0,
                  "same_study_indirect_links": 0, "units_with_same_study_indirect_links": 0,
                  "of_those_no_route_left": 0, "lines_blanked": 0}
    for unit in ranked:
        # `valued` keeps a unit's valuation between calls that analyse overlapping sets of units
        if valued is not None and unit.key in valued:
            row, detail, unit_checks = valued[unit.key]
        else:
            row, detail, unit_checks = value_unit(unit, records[unit.key], policies, legacy, kb.diseases)
            if valued is not None:
                valued[unit.key] = (row, detail, unit_checks)
        rows.append(row)
        for name, routes in detail.items():
            pattern_routes[name].extend(routes)
        for key in _CHECKS_ZERO + ("requests", "sex_specific_routes"):
            checks[key] += unit_checks[key]
        checks["errors"].extend(unit_checks["errors"])
        parity = max(parity, unit_checks["parity"])
        held = holdout(kb, unit.compound, unit.disease, unit.extra_studies)
        indirect = [link for link in held.same_study if node_kind(link.dst) is not None]
        held_stats["links_hidden"] += len(held.hidden_links)
        held_stats["nulls_hidden"] += len(held.hidden_nulls)
        held_stats["same_study_links"] += len(held.same_study)
        held_stats["same_study_links_of_another_compound"] += sum(1 for link in held.same_study if link.src != unit.compound)
        held_stats["units_with_same_study_links"] += int(bool(held.same_study))
        held_stats["same_study_indirect_links"] += len(indirect)
        held_stats["units_with_same_study_indirect_links"] += int(bool(indirect))
        held_stats["of_those_no_route_left"] += int(bool(indirect) and row["status"] == "no_route")
        if unit.trial:
            # what the trial's own identifiers removed beyond the unit's direct records
            mine = set(holdout(kb, unit.compound, unit.disease).same_study)
            held_stats["links_on_the_trial_itself"] = held_stats.get("links_on_the_trial_itself", 0) + \
                sum(1 for link in held.same_study if link not in mine)
        held_stats["lines_blanked"] += sum(len(lines) for lines in held.blanked.values())
    checks["ok"] = not checks["errors"] and all(checks[key] == 0 for key in _CHECKS_ZERO)

    def balance(selection: Sequence[dict]) -> dict:
        return {"units": len(selection), **{label: sum(1 for r in selection if r["label"] == label) for label in LABELS},
                "compounds": len({r["compound"] for r in selection}),
                "compounds_by_label": {label: len({r["compound"] for r in selection if r["label"] == label})
                                       for label in LABELS},
                "other_compounds": len({r["compound"] for r in selection if r["label"] in ("null", "harm")}),
                "benefit_outcome_cited": sum(1 for r in selection if r["label"] == "benefit" and r["study_cited"]),
                "benefit_approval_only": sum(1 for r in selection if r["label"] == "benefit" and not r["study_cited"])}

    with_route = [row for row in rows if row["status"] == "route"]
    without = [row for row in rows if row["status"] == "no_route"]
    legacy_scores = [row["scores"]["legacy"]["score"] for row in with_route]
    common = collections.Counter(round(s, 9) for s in legacy_scores).most_common(1)
    policy_ids = list(policies)
    by_policy = {pid: summarise_policy(rows, pid, draws) for pid in policy_ids}
    for pid in policy_ids:
        scores = [round(row["scores"][pid]["score"], 9) for row in with_route]
        top = collections.Counter(scores).most_common(1)
        by_policy[pid]["distinct_scores"] = len(set(scores))
        by_policy[pid]["most_common_score"] = {"score": top[0][0], "units": top[0][1]} if top else None
    return {
        "knowledge_base": {"stack_sha256": kb.stack_sha256, "files": [p.name for p in kb.paths], "links": len(kb.links),
                           "human_nulls": len(kb.nulls), "evidence_ids": len(kb.rows), "pools": len(kb.pools),
                           "pool_compounds": len(kb.compounds),
                           "pc_groups": {sex: len(groups) for sex, groups in kb.pc_groups.items()},
                           "causes_of_death": sorted(kb.causes_of_death)},
        "hand_set": {"chain_discount": kb.chain_discount, "discount_used_by_the_engine": discount, "libpln_leak": leak,
                     "tier_confidence": {tier: kb.tier_confidence[tier] for tier in sorted(kb.tier_confidence)}},
        "units": {"total": len(units), "ranked": len(ranked), "sampled": False,
                  "by_label": {label: sum(1 for u in units if u.label == label) for label in LABELS},
                  "by_basis": _count(u.basis for u in units),
                  "compounds": len({u.compound for u in units}), "diseases": len({u.disease for u in units}),
                  "outcome_studies": len({p for u in units for r in u.records() for p in r["pmids"]}),
                  "per_disease": _count(u.disease for u in units),
                  "not_runnable": [{"unit": u.key, "label": u.label, "reason": u.not_runnable} for u in units if u.not_runnable]},
        "holdout": held_stats,
        "requests": {"total": checks["requests"], "errors": checks["errors"]},
        "checks": {**{key: checks[key] for key in _CHECKS_ZERO}, "sex_specific_routes": checks["sex_specific_routes"],
                   "ok": checks["ok"]},
        "parity": {"ok": parity <= PARITY_TOL, "max_abs_difference": parity, "tolerance": PARITY_TOL},
        "coverage": {"ranked": balance(rows), "route_left": balance(with_route), "no_route_left": balance(without),
                     "no_route_but_animal_evidence_named": sum(1 for row in without if row.get("animal_named_only")),
                     "errors": sum(1 for row in rows if row["status"] == "error"),
                     "legacy_most_common_score": {"score": common[0][0], "units": common[0][1]} if common else None},
        "policies": [{"id": "legacy", "note": "the default rule set: the engine's own numbers", **legacy.describe()}]
                    + [{"id": spec["id"], "note": spec.get("note"), **spec["policy"].describe()} for spec in specs],
        "by_policy": by_policy,
        "patterns": summarise_patterns(rows, pattern_routes, discount, len(rows)),
        "other_units": list_other_units(rows, policy_ids),
        "_rows": rows,
    }


def _compact_row(row: dict) -> dict:
    scores = row.get("scores") or {}
    out = {"unit": row["unit"], "label": row["label"], "basis": row["basis"], "status": row["status"],
           "routes": row.get("routes", 0), "animal_routes": row.get("animal_routes", 0),
           "patterns": {name: p["direction"] for name, p in (row.get("patterns") or {}).items()},
           "scores": {pid: s["score"] for pid, s in scores.items()}}
    if "legacy" in scores:
        out["legacy_sides"] = {"protective": scores["legacy"]["protective"], "harmful": scores["legacy"]["harmful"]}
    return out


def _rounded(value: Any, digits: int = 9) -> Any:
    """Floats rounded so the files do not carry the last bits of a sum (bools and ints are left alone)."""
    if isinstance(value, float):
        return round(value, digits)
    if isinstance(value, dict):
        return {key: _rounded(v, digits) for key, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_rounded(v, digits) for v in value]
    return value


#: how many null or harm results with a route left the registry draw aimed for (docs/atlas_pln/eval/TRIAL_OUTCOMES.md)
REGISTRY_TARGET = 40
_SET_KEYS = ("units", "holdout", "requests", "checks", "parity", "coverage")
_SET_POLICY_KEYS = ("comparisons", "benefit_scores", "other_scores", "sign_agreement", "calibration", "distinct_scores",
                    "most_common_score")
_SET_PATTERN_KEYS = ("pattern", "units", "labelled", "by_label", "direction", "hits", "hit_share", "interval",
                     "benefit_share", "other", "other_called_protective")


def _unit_set(kb: Kb, units: Sequence[Unit], records: dict, *, samples: int, draws: int, valued: dict,
              list_others: bool = False) -> tuple[dict, list]:
    """One set of units analysed as the knowledge base's own are, kept to what the registry section prints, with the
    differences between the rule sets. `list_others` keeps the units that are not a plain benefit one by one."""
    full = analyse(kb, units, records, samples=samples, draws=draws, valued=valued)
    rows = full.pop("_rows")
    ids = [p["id"] for p in full["policies"]]
    out = {key: full[key] for key in _SET_KEYS}
    out["by_policy"] = {pid: {key: full["by_policy"][pid][key] for key in _SET_POLICY_KEYS} for pid in ids}
    out["differences"] = policy_differences(rows, ids, draws)
    out["patterns"] = [{key: p[key] for key in _SET_PATTERN_KEYS} for p in full["patterns"]]
    if list_others:
        # a registry unit is named by its trial; the publications the registry links to it are in the trial-outcomes file
        out["other_units"] = [{key: value for key, value in entry.items() if key != "pmids"}
                              for entry in full["other_units"]]
    return out, rows


def registry_results(kb: Kb, units: Sequence[Unit], records: dict, rows: Sequence[dict], path: Path, store: Path, *,
                     samples: int, draws: int, workers: int, reuse: bool, data_dir: Optional[Path],
                     drugage_source: Optional[Path], progress: Callable[[str], None]) -> dict:
    """The trial outcomes drawn from the registry, as extra units: each held out and ranked as the knowledge base's own
    units are, then three sets side by side: the knowledge base's own units, the registry units alone, and both (a
    registry unit whose trial the knowledge base already holds for the same compound and disease is the knowledge base's
    unit there, with the knowledge base's label). Beside them: the registry units without those only an audit request
    could rank, and the registry units taken a pair at a time, as the knowledge base's own are."""
    drawn = trial_units(kb, path)
    extra = [u for u in drawn["units"] + drawn["pairs"] if not u.not_runnable]
    progress(f"{len(drawn['units'])} registry units and {len(drawn['pairs'])} pairs; ranking {len(extra)}")
    more = run_units(kb, extra, store, data_dir=data_dir, drugage_source=drugage_source, workers=workers, reuse=reuse,
                     progress=progress, trial_outcomes=path)
    everything = {**records, **more}
    valued: dict = {}
    kb_units = [u for u in units if u.key in records]
    twins = {u.key: kb_twin(kb, units, u) for u in drawn["units"]}
    sets: dict = {}
    registry, registry_rows = _unit_set(kb, drawn["units"], everything, samples=samples, draws=draws, valued=valued,
                                        list_others=True)
    sets["registry"] = registry
    sets["registry_in_pool"], _ = _unit_set(kb, [u for u in drawn["units"] if not u.audit], everything,
                                            samples=samples, draws=draws, valued=valued)
    sets["registry_pairs"], _ = _unit_set(kb, drawn["pairs"], everything, samples=samples, draws=draws, valued=valued)
    both = list(units) + [u for u in drawn["units"] if twins[u.key] is None]
    sets["both"], _ = _unit_set(kb, both, everything, samples=samples, draws=draws, valued=valued)
    ids = list(next(iter(sets.values()))["by_policy"])
    status = {row["unit"]: row["status"] for row in list(rows) + registry_rows}
    held = []
    for u in drawn["units"]:
        twin = twins[u.key]
        if twin is not None:
            held.append({"unit": u.key, "label": u.label, "knowledge_base_unit": twin.key,
                         "knowledge_base_label": twin.label, "agree": twin.label == u.label,
                         "knowledge_base_unit_ranked": twin.key in records, "route_left": status.get(u.key) == "route"})
    elsewhere = [{"unit": u.key, "label": u.label, "knowledge_base_unit": other.key, "knowledge_base_label": other.label}
                 for u in drawn["units"] for other in kb_cousins(kb, units, u)]
    left = registry["coverage"]["route_left"]
    return {
        "file": drawn["file"], "sha256": drawn["sha256"], "schema": drawn["schema"],
        "records": len(drawn["units"]), "trials": len({u.trial for u in drawn["units"]}), "pairs": len(drawn["pairs"]),
        "audit_units": sum(1 for u in drawn["units"] if u.audit),
        "target_null_or_harm_with_a_route": REGISTRY_TARGET, "null_or_harm_with_a_route": left["null"] + left["harm"],
        "knowledge_base_differences": policy_differences(rows, ids, draws),
        "already_in_the_knowledge_base": held, "same_trial_under_another_disease": elsewhere,
        "sets": sets, "unit_rows": [_compact_row(row) for row in registry_rows],
        "_knowledge_base_units_ranked": len(kb_units),
    }


def run(label: str = DEFAULT_LABEL, *, reuse: bool = False, workers: int = DEFAULT_WORKERS,
        samples: int = DEFAULT_SAMPLES, runs_dir: Path = RUNS_DIR, limit: Optional[int] = None,
        data_dir: Optional[Path] = None, drugage_source: Optional[Path] = None, draws: int = BOOTSTRAP_DRAWS,
        atlas_data: Path = ATLAS_DATA, human_evidence: Path = HUMAN_EVIDENCE,
        progress: Callable[[str], None] = print, trial_outcomes: Optional[Path] = None) -> dict:
    """Hold out and rank every unit (or read the stored runs), value the result under each policy and return the
    results the report is rendered from. `limit` takes only the first N units by name: a dry run, marked as such.
    `trial_outcomes` adds the registry-drawn trial outcomes of that file as extra units (`registry_results`); what is
    reported of the knowledge base's own units does not change."""
    kb = Kb.load(data_dir)
    units = find_units(kb)
    selected = [unit for unit in units if not unit.not_runnable]
    if limit:
        selected = selected[:limit]
    progress(f"{len(units)} units; ranking {len(selected)}, {workers} at a time")
    records = run_units(kb, selected, Path(runs_dir) / label / "units", data_dir=data_dir, drugage_source=drugage_source,
                        workers=workers, reuse=reuse, progress=progress)
    results = analyse(kb, units, records, samples=samples, draws=draws)
    rows = results.pop("_rows")
    results["candidate_negatives"] = candidate_negatives(kb, rows, atlas_data, human_evidence)
    marked = selection_records(atlas_data)
    marked_units = {f"{r['compound']}|{d}" for r in marked for d in r["diseases"]}
    results["selected_because_a_route_existed"] = {
        "marker": SELECTION_MARKER, "records": marked,
        "units_with_a_route_left": sorted(row["unit"] for row in rows if row["unit"] in marked_units
                                          and row["status"] == "route" and row["label"] in ("null", "harm"))}
    results["unit_rows"] = [_compact_row(row) for row in rows]
    if trial_outcomes is not None:
        drawn = registry_results(kb, units, records, rows, Path(trial_outcomes), Path(runs_dir) / label / "units",
                                 samples=samples, draws=draws, workers=workers, reuse=reuse, data_dir=data_dir,
                                 drugage_source=drugage_source, progress=progress)
        drawn.pop("_knowledge_base_units_ranked")
        results["trial_outcomes"] = drawn
    head = {"generated_by": "scripts/atlas/eval/backtest.py", "label": label, "limited_to_first_units": limit or None,
            "score_bins": score_bin_labels(), "bootstrap_draws": draws}
    return _rounded({**head, **results})


# ── the Markdown ─────────────────────────────────────────────────────────────────

def _f(x: Any, digits: int = 3) -> str:
    return "n/a" if x is None else f"{x:.{digits}f}"


def _pct(x: Any, digits: int = 0) -> str:
    return "n/a" if x is None else f"{100 * x:.{digits}f}%"


def _of(k: int, n: int) -> str:
    return f"{k} of {n}" + (f" ({100 * k / n:.0f}%)" if n else "")


def _iv(interval: Any, digits: int = 2) -> str:
    if isinstance(interval, dict):
        interval = [interval.get("low"), interval.get("high")]
    if not interval or interval[0] is None or interval[1] is None:
        return "n/a"
    return f"{interval[0]:.{digits}f} to {interval[1]:.{digits}f}"


def _cell(text: Any) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" if n == 1 else f"{n} {word}s"


def _names(ids: Sequence[str]) -> str:
    return ", ".join(f"`{pid}`" for pid in ids)


def needed_for_half_width(half_width: float) -> int:
    """How many independent non-benefit units an AUC near 0.5 needs for a 95% interval of that half-width when benefit
    units are plentiful: the Mann-Whitney standard error is then about sqrt(1 / (12 m))."""
    return int(math.ceil((1.959963984540054 / half_width) ** 2 / 12.0))


def _primary(results: dict) -> dict:
    """{policy id: its primary comparison} for the policies whose AUC and interval exist."""
    out = {}
    for policy in results["policies"]:
        c = results["by_policy"][policy["id"]]["comparisons"]["route_left"]
        if c["auc"] is not None and c["interval"] and c["interval"]["low"] is not None:
            out[policy["id"]] = c
    return out


def findings(results: dict) -> list[str]:
    """The summary sentences. Each is computed from the results and worded by what they show; none is written for one
    particular outcome."""
    cov, by = results["coverage"], results["by_policy"]
    ranked, left, none = cov["ranked"], cov["route_left"], cov["no_route_left"]
    ids = [p["id"] for p in results["policies"]]
    other = left["null"] + left["harm"]
    checked = bool(results["checks"]["ok"] and results["parity"]["ok"])
    out: list[str] = []
    if not checked:
        out.append("**A check failed (see Checks at the end): no figure below should be used until it is fixed.**")
    units = results["units"]
    labels = units["by_label"]
    partly = units["ranked"] != units["total"]
    out.append(
        f"**Class balance.** {units['total']} units: {labels['benefit']} benefit, {labels['null']} null, "
        f"{labels['harm']} harm and {labels['mixed']} mixed (records that disagree). "
        + (f"{units['ranked']} of them were run. " if partly else "")
        + f"{_of(ranked['benefit_approval_only'], ranked['benefit'])} benefit labels"
        + (" among those" if partly else "")
        + f" are approvals that cite no outcome study. With the result hidden, {left['units']} units keep a route the "
          f"ranker scores: {left['benefit']} benefit, {left['null']} null, {left['harm']} harm, {left['mixed']} mixed. "
          f"Every comparison below rests on those {_plural(other, 'null or harm unit')}, from "
          f"{_plural(left['other_compounds'], 'compound')}.")
    named = cov["no_route_but_animal_evidence_named"]
    out.append(
        f"**The hold-out leaves little to score.** {_of(none['units'], ranked['units'])} units have no route left: the "
        f"hidden records were everything the ranker's score for the pair rested on"
        + (f" (for {named} of them the only other evidence is animal lifespan data, which the ranker does not count for a "
           f"disease that is no cause of death in a PC row)" if named else "") + ".")
    usable = _primary(results)
    spanning = [pid for pid, c in usable.items() if c["interval"]["low"] <= 0.5 <= c["interval"]["high"]]
    if usable:
        listing = "; ".join(f"`{pid}` {_f(c['auc'], 2)} ({_iv(c['interval'])})" for pid, c in usable.items())
        aucs = [c["auc"] for c in usable.values()]
        widths = [c["interval"]["high"] - c["interval"]["low"] for c in usable.values()]
        if len(spanning) == len(usable):
            verdict = "Every interval contains 0.5, which is no separation"
        elif not spanning:
            verdict = "No interval contains 0.5"
        else:
            verdict = f"The interval contains 0.5 (no separation) for {len(spanning)} of {len(usable)} rule sets"
        text = (f"**Route-only score against the trial result, per rule set.** AUC with its 95% interval: {listing}. "
                f"{verdict}.")
        if len(usable) > 1 and max(aucs) - min(aucs) < min(widths):
            text += (f" The rule sets differ by {_f(max(aucs) - min(aucs), 2)} at most and the narrowest interval is "
                     f"{_f(min(widths), 2)} wide, so this backtest cannot rank them.")
        out.append(text)
    else:
        out.append("**No AUC can be computed**: the units with a route left do not include both a benefit and a null or "
                   "harm unit.")
    above = {pid: by[pid]["other_scores"] for pid in ids}
    if other and all(o["above_zero"] == o["n"] for o in above.values()):
        out.append(f"**Every null or harm unit that kept a route was scored as protective**, under every rule set "
                   f"({other} of {other} scores above zero).")
    elif other:
        counts = "; ".join(f"`{pid}` {o['above_zero']} of {o['n']}" for pid, o in above.items())
        out.append(f"**Null and harm units scored above zero (as protective):** {counts}.")
    marked = (results.get("selected_because_a_route_existed") or {}).get("units_with_a_route_left") or []
    if marked and other:
        out.append(
            f"**The negative set is not a fair sample.** {len(marked)} of those {other} null and harm units are records "
            f"that `data/atlas/outcomes_risks.json` says were added because the biomarker layer had given the compound a "
            f"protective surrogate route. They are known mistakes of the routes, entered to correct them, so they "
            f"overstate how often a route is wrong"
            + ("; the benefit labels, mostly approvals, overstate how often a drug works."
               if 2 * ranked["benefit_approval_only"] > ranked["benefit"] else "."))
    patterns = [p for p in results["patterns"] if p["labelled"]]
    if patterns:
        parts = "; ".join(f"{p['pattern']}: {_of(p['hits'], p['labelled'])}" for p in patterns)
        text = f"**Route patterns: how often a pattern pointed the way the trial went.** {parts}."
        nodes = [n for p in patterns for n in p.get("by_node") or () if n["labelled"]]
        if len(nodes) > 1:
            worst = min(nodes, key=lambda n: (n["hit_share"], -n["labelled"], n["node"]))
            best = max(nodes, key=lambda n: (n["hit_share"], n["labelled"], n["node"]))
            text += (f" By the node in the middle of a two-link route the share runs from "
                     f"{_of(worst['hits'], worst['labelled'])} (`{worst['node']}`) to "
                     f"{_of(best['hits'], best['labelled'])} (`{best['node']}`).")
        if not any(p["hit_share"] > p["benefit_share"] + 1e-12 for p in patterns):
            text += (" No pattern points the right way more often than calling every one of its units protective would, "
                     "so these shares measure how the units were collected, not what a pattern knows.")
        out.append(text)
    if usable and len(spanning) == len(usable):
        lows = [c["interval"]["low"] for c in usable.values()]
        highs = [c["interval"]["high"] for c in usable.values()]
        out.append(
            "**What the numbers can and cannot support.** They support that "
            + ("the harness does what it says (the hold-out and read-out checks at the end pass) and that, "
               if checked else "")
            + "on the outcomes this knowledge base holds, no rule set shows a "
            "route-only score that separates benefit from null and harm. They do not support the opposite claim, that "
            f"the routes carry no signal: intervals from {_f(min(lows), 2)} to {_f(max(highs), 2)} are compatible with a "
            "useful ranker and with a useless one. They cannot rank the rule sets, give a measured replacement for the "
            "per-hop discount or the translation constants, or say whether a stated 0.7 is right 70% of the time. Each "
            "of those needs a negative set that was not chosen by looking at the routes (see Limits and the candidate "
            "negatives).")
    elif usable:
        outside = [pid for pid in usable if pid not in spanning]
        higher = [pid for pid in outside if usable[pid]["interval"]["low"] > 0.5]
        lower = [pid for pid in outside if usable[pid]["interval"]["high"] < 0.5]
        out.append(
            "**What the numbers can and cannot support.** "
            + (f"For {_names(higher)} the interval lies above 0.5: on these units the route-only score separates benefit "
               f"from null and harm better than chance. " if higher else "")
            + (f"For {_names(lower)} the interval lies below 0.5: on these units the route-only score orders benefit "
               f"below null and harm. " if lower else "")
            + f"With {_plural(other, 'null or harm unit')} from {_plural(left['other_compounds'], 'compound')} the sample "
              f"is small; see Limits for how it was collected.")
    registry = registry_finding(results)
    if registry:
        out.append(registry)
    return out


def _sides(by_policy: dict, ids: Sequence[str]) -> tuple[list[str], list[str], list[str]]:
    """The rule sets whose interval of the primary comparison lies wholly above 0.5, wholly below it, and neither."""
    above, below, neither = [], [], []
    for pid in ids:
        interval = by_policy[pid]["comparisons"]["route_left"]["interval"]
        if not interval or interval["low"] is None:
            continue
        (above if interval["low"] > 0.5 else below if interval["high"] < 0.5 else neither).append(pid)
    return above, below, neither


def _verdict(by_policy: dict, ids: Sequence[str]) -> str:
    """Whether a rule set separates benefit from null and harm, in the rule's own terms (TRIAL_OUTCOMES.md): its
    interval lies wholly above 0.5."""
    above, below, neither = _sides(by_policy, ids)
    if not (above or below or neither):
        return "no AUC can be computed (one of the two classes is empty)"
    parts = []
    if above:
        parts.append(f"{_names(above)} {'separates' if len(above) == 1 else 'separate'} benefit from null and harm "
                     f"(the interval lies wholly above 0.5)")
    if below:
        parts.append(f"{_names(below)} {'orders' if len(below) == 1 else 'order'} benefit BELOW null and harm (the "
                     f"interval lies wholly below 0.5)")
    if neither:
        parts.append(("no rule set separates benefit from null and harm (every interval includes 0.5)" if not parts
                      else f"for {_names(neither)} the interval includes 0.5"))
    return "; ".join(parts)


def _apart(differences: Sequence[dict]) -> str:
    told = [d for d in differences if d["told_apart"]]
    measured = [d for d in differences if d["difference"] is not None]
    if not measured:
        return "no difference between two rule sets can be computed"
    if not told:
        return f"no two rule sets are told apart (each of the {len(measured)} intervals of a difference includes 0)"
    return (f"{len(told)} of {len(measured)} pairs of rule sets are told apart: "
            + "; ".join(f"`{d['first']}` {'above' if d['difference'] > 0 else 'below'} `{d['second']}` by "
                        f"{_f(abs(d['difference']), 3)}" for d in told))


def _not_repeated(own: Sequence[dict], drawn: Sequence[dict]) -> Optional[str]:
    """What the registry-drawn units show for the pairs of rule sets that the knowledge base's own units tell apart."""
    told = [d for d in own if d["told_apart"]]
    if not told:
        return None
    there = {(d["first"], d["second"]): d for d in drawn}
    again = sum(1 for d in told if there[(d["first"], d["second"])]["told_apart"])
    sign = sum(1 for d in told if (there[(d["first"], d["second"])]["difference"] or 0.0) * d["difference"] > 0)
    return (f"of the {_plural(len(told), 'pair')} of rule sets that the knowledge base's own units tell apart, "
            f"{again} {'is' if again == 1 else 'are'} told apart on the registry-drawn units, and in {sign} the "
            f"difference has the same sign there")


def registry_finding(results: dict) -> Optional[str]:
    """The summary sentence of the registry-drawn set, worded by what the results show."""
    drawn = results.get("trial_outcomes")
    if not drawn:
        return None
    ids = [p["id"] for p in results["policies"]]
    alone, both = drawn["sets"]["registry"], drawn["sets"]["both"]
    ranked, left = alone["coverage"]["ranked"], alone["coverage"]["route_left"]
    reached, target = drawn["null_or_harm_with_a_route"], drawn["target_null_or_harm_with_a_route"]
    aucs = [alone["by_policy"][pid]["comparisons"]["route_left"]["auc"] for pid in ids]
    aucs = [a for a in aucs if a is not None]
    main = alone["by_policy"]["legacy"]["comparisons"]["route_left"]
    both_left = both["coverage"]["route_left"]
    repeated = _not_repeated(drawn["knowledge_base_differences"], alone["differences"])
    return (
        f"**With the trial outcomes drawn from the registry.** {drawn['records']} trial results of "
        f"{_plural(drawn['trials'], 'trial')}, drawn by a rule that looks at no route "
        f"(`TRIAL_OUTCOMES.md`): {ranked['benefit']} benefit, {ranked['null']} null, {ranked['harm']} harm among those "
        f"run. {left['units']} keep a route after the hold-out: {left['benefit']} benefit against "
        f"{_plural(reached, 'null or harm result')} from {_plural(left['other_compounds'], 'compound')} (the target was "
        f"{target}: {'reached' if reached >= target else 'not reached'}). "
        + (f"On these units alone the AUC of `legacy` is {_f(main['auc'], 2)} ({_iv(main['interval'])}) and the rule "
           f"sets range from {_f(min(aucs), 2)} to {_f(max(aucs), 2)}: " if aucs else "On these units alone ")
        + _verdict(alone["by_policy"], ids) + ". " + _apart(alone["differences"]).capitalize() + ". "
        + (f"{repeated[0].upper()}{repeated[1:]}. " if repeated else "")
        + f"With the knowledge base's own units added ({both_left['benefit']} benefit against "
          f"{both_left['null'] + both_left['harm']} null or harm with a route left): "
        + _verdict(both["by_policy"], ids) + "; " + _apart(both["differences"]) + ".")


def render_registry(results: dict) -> list[str]:
    """The section on the registry-drawn trial outcomes: the class balance first, then each rule set on three sets of
    units (the knowledge base's own, the registry-drawn alone, both), the differences between the rule sets, and the
    same on other cuts. Empty when the run had no trial outcomes."""
    drawn = results.get("trial_outcomes")
    if not drawn:
        return []
    ids = [p["id"] for p in results["policies"]]
    sets = drawn["sets"]
    own = {"coverage": results["coverage"], "by_policy": results["by_policy"],
           "differences": drawn["knowledge_base_differences"]}
    alone, both, pool, pairs = sets["registry"], sets["both"], sets["registry_in_pool"], sets["registry_pairs"]
    named = (("the knowledge base's own units", own), ("the registry-drawn units alone", alone),
             ("both together", both))
    lines: list[str] = []
    add = lines.append
    add("## With the trial outcomes drawn from the registry")
    add("")
    add(f"`{drawn['file']}` (sha256 `{drawn['sha256'][:12]}`) holds trial results drawn from ClinicalTrials.gov by one "
        f"rule that looks at no route and no stored result (`TRIAL_OUTCOMES.md`, which also gives the screening counts "
        f"and how each label was read). A record is one trial, one compound, one disease area and the label read from "
        f"the trial's primary outcome: *benefit*, *null* or *harm*. Each record is a unit here: {drawn['records']} units "
        f"from {_plural(drawn['trials'], 'trial')}, over {drawn['pairs']} (compound, disease) pairs. A unit is held out "
        f"exactly as the knowledge base's own units are, and in addition every link that rests on the trial itself (its "
        f"NCT id, or a publication the registry links to it) is hidden. Nothing is added to the knowledge base and the "
        f"label is never shown to the ranker.")
    add("")
    add("### Class balance")
    add("")
    add("| set | units run | benefit | null | harm | mixed | compounds | with a route left: benefit | null | harm | "
        "compounds behind the null or harm units with a route left |")
    add("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for name, part in named:
        r, l = part["coverage"]["ranked"], part["coverage"]["route_left"]
        add(f"| {name} | {r['units']} | {r['benefit']} | {r['null']} | {r['harm']} | {r['mixed']} | {r['compounds']} | "
            f"{l['benefit']} | {l['null']} | {l['harm']} | {l['other_compounds']} |")
    add("")
    reached, target = drawn["null_or_harm_with_a_route"], drawn["target_null_or_harm_with_a_route"]
    r, l, n = alone["coverage"]["ranked"], alone["coverage"]["route_left"], alone["coverage"]["no_route_left"]
    main = alone["by_policy"]["legacy"]["comparisons"]["route_left"]["interval"]
    half = (main["high"] - main["low"]) / 2 if main and main["low"] is not None else None
    add(f"- The draw aimed at {target} null or harm results that keep a route after the hold-out. It reached "
        f"**{reached}**, from {_plural(l['other_compounds'], 'compound')}"
        + (f". About {needed_for_half_width(0.10)} independent ones were expected to give an interval of ±0.10; the "
           f"interval of `legacy` below is ±{_f(half, 2)}, because the results are not independent: they come from "
           f"{_plural(l['other_compounds'], 'compound')}, and the {l['benefit']} benefit results beside them from "
           f"{l['compounds_by_label']['benefit']}" if half is not None else "") + ".")
    add(f"- {_of(n['units'], r['units'])} registry-drawn units have no route left once the result is hidden "
        f"({n['benefit']} benefit, {n['null']} null, {n['harm']} harm): they have no prediction and are in no AUC "
        f"except the one that says so.")
    missing = alone["units"]["not_runnable"]
    if missing:
        add(f"- {_plural(len(missing), 'record')} could not be asked of the ranker: "
            + "; ".join(f"{u['unit'].replace('|', ' / ')} ({u['reason']})" for u in missing[:8])
            + ("; ..." if len(missing) > 8 else "") + ".")
    if drawn["audit_units"]:
        add(f"- {_of(drawn['audit_units'], drawn['records'])} units are of a compound that is outside the candidate "
            f"pool of the trial's disease. The ranker answers for such a compound only in an audit request (one named "
            f"compound, no outside lookup). {pool['coverage']['route_left']['units']} units with a route left remain "
            f"when they are set aside; that cut is under \"The same on other cuts\".")
    held = drawn["already_in_the_knowledge_base"]
    if held:
        agree = sum(1 for h in held if h["agree"])
        add(f"- For {_plural(len(held), 'unit')} the knowledge base already holds the trial for the same compound and "
            f"disease (one of its records cites a publication the registry links to the trial). The label read from the "
            f"registry and the knowledge base's own label agree in {_of(agree, len(held))}"
            + ("" if agree == len(held) else ": the others are "
               + "; ".join(f"{h['unit'].replace('|', ' / ')} (read {h['label']}, knowledge base "
                           f"{h['knowledge_base_label']})" for h in held if not h["agree"]))
            + ". In \"both together\" such a trial is counted once, as the knowledge base's unit with the knowledge "
              "base's label.")
    else:
        add("- No registry-drawn trial is already held by the knowledge base for the same compound and disease.")
    elsewhere = drawn["same_trial_under_another_disease"]
    if elsewhere:
        add(f"- {_plural(len(elsewhere), 'time')} the knowledge base holds a registry-drawn trial under another disease "
            f"of the same compound. Those are different units and both stay: "
            + "; ".join(f"{e['unit'].replace('|', ' / ')} ({e['label']}) and {e['knowledge_base_unit'].replace('|', ' / ')} "
                        f"({e['knowledge_base_label']})" for e in elsewhere[:8])
            + ("; ... (all in the JSON)" if len(elsewhere) > 8 else "") + ".")
    add(f"- Units are not independent: several trials test one compound, and one compound's units share its routes. "
        f"The intervals resample whole compounds, and the cut \"a pair at a time\" counts each (compound, disease) pair "
        f"once.")
    add("")
    add("### Each rule set on the three sets")
    add("")
    add("AUC of the route-only score, benefit against null and harm, among the units with a route left; the 95% "
        f"interval over {results['bootstrap_draws']:,} resamples of whole compounds; then the number of benefit and of "
        "null or harm units. A rule set *separates* benefit from null and harm when its interval lies wholly above 0.5.")
    add("")
    add("| rule set | " + " | ".join(name for name, _ in named) + " |")
    add("|---|---|---|---|")
    for pid in ids:
        cells = []
        for _, part in named:
            c = part["by_policy"][pid]["comparisons"]["route_left"]
            cells.append(f"{_f(c['auc'], 2)} ({_iv(c['interval'])}; {c['benefit']} / {c['other']})")
        add(f"| `{pid}` | " + " | ".join(cells) + " |")
    add("")
    for name, part in named:
        add(f"- On {name}: {_verdict(part['by_policy'], ids)}.")
    add("")
    add("### Whether the rule sets are told apart")
    add("")
    add("The difference between two rule sets' AUCs (the first minus the second) with its 95% interval over the same "
        "resamples of whole compounds for both. Two rule sets are *told apart* when that interval excludes 0 (marked "
        "in bold).")
    add("")
    add("| first | second | " + " | ".join(name for name, _ in named) + " |")
    add("|---|---|---|---|---|")
    tables = [{(d["first"], d["second"]): d for d in part["differences"]} for _, part in named]
    for key in tables[1]:
        cells = []
        for table in tables:
            d = table.get(key)
            if d is None or d["difference"] is None:
                cells.append("n/a")
                continue
            text = f"{d['difference']:+.3f} ({_iv(d['interval'], 3)})"
            cells.append(f"**{text}**" if d["told_apart"] else text)
        add(f"| `{key[0]}` | `{key[1]}` | " + " | ".join(cells) + " |")
    add("")
    for name, part in named:
        add(f"- On {name}: {_apart(part['differences'])}.")
    repeated = _not_repeated(own["differences"], alone["differences"])
    if repeated:
        kb_left = own["coverage"]["route_left"]
        add(f"- {repeated[0].upper()}{repeated[1:]}. On the knowledge base's own units every difference rests on the "
            f"same {_plural(kb_left['null'] + kb_left['harm'], 'null or harm unit')} from "
            f"{_plural(kb_left['other_compounds'], 'compound')} (see Limits for how they came to be recorded); a "
            f"difference the registry-drawn units do not show is a statement about those units, not about the rule "
            f"sets.")
    add("")
    add("### The same on other cuts of the registry-drawn units")
    add("")
    add("AUC (95% interval; benefit / null or harm units). *In the pool*: without the units only an audit request can "
        "rank. *A pair at a time*: every drawn trial of a (compound, disease) pair together, as the knowledge base's "
        "own units are; a pair whose trials disagree is *mixed* and is left out. *Every unit*: a unit with no route "
        "left scored 0. *Against null only*: the harm units left out.")
    add("")
    add("| rule set | in the pool | a pair at a time | every unit (no route left = 0) | benefit against null only |")
    add("|---|---|---|---|---|")
    for pid in ids:
        cells = []
        for part, comparison in ((pool, "route_left"), (pairs, "route_left"), (alone, "all_units"),
                                 (alone, "route_left_benefit_vs_null")):
            c = part["by_policy"][pid]["comparisons"][comparison]
            cells.append(f"{_f(c['auc'], 2)} ({_iv(c['interval'])}; {c['benefit']} / {c['other']})")
        add(f"| `{pid}` | " + " | ".join(cells) + " |")
    add("")
    pr = pairs["coverage"]["ranked"]
    add(f"- A pair at a time there are {pr['units']} pairs: {pr['benefit']} benefit, {pr['null']} null, {pr['harm']} "
        f"harm and {pr['mixed']} mixed (trials of one pair that disagree).")
    add("")
    add("### Which routes are left for the registry-drawn units")
    add("")
    add("A pattern's direction for a unit is the sign of the score its own routes give under the default read-out. It "
        "pointed the way the trial went when it was protective and the label is benefit, or harmful and the label is "
        "harm; a null trial went no way.")
    add("")
    add("| pattern | units where it was left | benefit / null / harm | pointed protective / harmful | pointed the way "
        "the trial went | 95% interval | benefit labels among its units | null or harm units it called protective |")
    add("|---|---:|---|---|---|---|---:|---|")
    for p in alone["patterns"]:
        d, c = p["direction"], p["by_label"]
        add(f"| {p['pattern']} | {p['units']} | {c['benefit']} / {c['null']} / {c['harm']} | {d['protective']} / "
            f"{d['harmful']}" + (f" ({d['undecided']} undecided)" if d["undecided"] else "")
            + f" | {_of(p['hits'], p['labelled'])} | {_iv(p['interval'])} | {_pct(p['benefit_share'], 1)} | "
              f"{p['other_called_protective']} of {p['other']} |")
    add("")
    legacy = alone["by_policy"]["legacy"]
    o, b, common, cal = legacy["other_scores"], legacy["benefit_scores"], legacy["most_common_score"], legacy["calibration"]
    if o["n"]:
        add(f"- Under `legacy`, {_of(o['above_zero'], o['n'])} null or harm units with a route left are scored above 0, "
            f"as are {_of(b['above_zero'], b['n'])} benefit units"
            + (": every unit with a route left is called protective, so the score can separate the classes only by "
               "its size." if o["above_zero"] == o["n"] and b["above_zero"] == b["n"] else "."))
    if common and l["units"]:
        add(f"- Scores tie heavily: {_of(common['units'], l['units'])} units with a route left have the score "
            f"{_f(common['score'], 4)}, and the {l['units']} units take {legacy['distinct_scores']} distinct scores.")
    if cal["n"]:
        add(f"- Of the {cal['n']} units with a route left, {_of(cal['benefit'], cal['n'])} are benefit (95% interval "
            f"{_iv(cal['interval'])}); the mean protective strength `legacy` states for them is "
            f"{_f(cal['protective_strength_mean'], 2)}, at a mean confidence of "
            f"{_f(cal['protective_confidence_mean'], 2)}. Unlike the share among the knowledge base's own units, this "
            f"one was not set by which results were recorded: success and failure entered by the same rule. It is the "
            f"share of drawn phase 3 trials with a clinical primary outcome that succeeded, among those whose compound "
            f"still has a route; a strength grades the size of an effect, so the two are not the same quantity.")
    add("")
    add("### The registry-drawn units with a route left, by compound")
    add("")
    by_compound: dict[str, dict] = {}
    for row in drawn["unit_rows"]:
        if row["status"] != "route":
            continue
        entry = by_compound.setdefault(row["unit"].split("|")[0], {"benefit": 0, "null": 0, "harm": 0, "scores": []})
        entry[row["label"]] += 1
        entry["scores"].append(row["scores"]["legacy"])
    order = sorted(by_compound, key=lambda c: (-(by_compound[c]["null"] + by_compound[c]["harm"]),
                                               -by_compound[c]["benefit"], c))
    shown = [c for c in order if by_compound[c]["null"] + by_compound[c]["harm"]]
    add(f"Compounds with a registry-drawn unit that has a route left: {len(by_compound)}. Of them, {len(shown)} have "
        f"a null or harm unit there and are listed. A compound's units share its routes, so their `legacy` scores "
        f"differ only where the diseases or the hidden studies do.")
    add("")
    add("| compound | benefit | null | harm | `legacy` score, lowest to highest |")
    add("|---|---:|---:|---:|---|")
    for compound in shown:
        e = by_compound[compound]
        low, high = min(e["scores"]), max(e["scores"])
        add(f"| {compound} | {e['benefit']} | {e['null']} | {e['harm']} | "
            + (_f(low, 4) if low == high else f"{_f(low, 4)} to {_f(high, 4)}") + " |")
    add("")
    only_benefit = len(by_compound) - len(shown)
    if only_benefit:
        add(f"- The other {_plural(only_benefit, 'compound')} have only benefit units with a route left "
            f"({sum(by_compound[c]['benefit'] for c in order if c not in shown)} units).")
        add("")
    checks_ok = all(part["checks"]["ok"] and part["parity"]["ok"] for part in (alone, both, pairs))
    h = alone["holdout"]
    add(f"- Checks on these runs: {alone['requests']['total']:,} requests for the registry-drawn units, "
        f"{len(alone['requests']['errors'])} refused or failed; the hold-out checks and the read-out parity "
        + ("hold" if checks_ok else "**FAILED** (see the JSON under `trial_outcomes.sets`)")
        + f". Beyond a unit's direct records, the trial's own identifiers removed "
          f"{_plural(h.get('links_on_the_trial_itself', 0), 'further link')}.")
    add("")
    return lines


def _stated(entry: dict) -> str:
    stated = entry.get("stated") or {}
    if stated.get("ratio") is None:
        return ""
    text = f"ratio {stated['ratio']}"
    if stated.get("interval"):
        text += f" ({stated['interval'][0]} to {stated['interval'][1]})"
    if stated.get("endpoint"):
        text = f"{stated['endpoint']}: {text}"
    if stated.get("endpoint_role") and str(stated["endpoint_role"]) not in str(stated.get("endpoint") or ""):
        text += f", {stated['endpoint_role']} endpoint"
    return text + ". "


def _held_now(entry: dict) -> str:
    """What the knowledge base holds today for a candidate negative."""
    pools = entry["pools"]
    where = (f"{len(pools)} candidate pools" if len(pools) > 6 else "the pool of " + ", ".join(pools)) if pools else None
    if not pools:
        return "the compound is in no candidate pool"
    if not entry["diseases"]:
        return f"the outcome is no disease of the atlas; the compound is in {where}"
    parts = []
    for unit in entry["kb_units"]:
        left = (f"route-only `legacy` score {_f(unit['legacy_score'], 3)}" if unit["status"] == "route"
                else "no route left after the hold-out")
        parts.append(f"{unit['unit'].split('|')[1]}: labelled {unit['label']} ({unit['basis']}), {left}")
    if parts:
        return "; ".join(parts)
    if entry["in_pool_of"]:
        return f"no direct human record for the pair; the compound is in the pool of {', '.join(entry['in_pool_of'])}"
    return f"no direct human record for the pair; the compound is in {where}, not in the pool of this disease"


def _negatives_table(entries: Sequence[dict]) -> list[str]:
    lines = ["| compound | disease of the trial | trial | what the source says | where | in the knowledge base now |",
             "|---|---|---|---|---|---|"]
    for e in entries:
        trial = ", ".join(x for x in (e.get("trial"), f"PMID {e['pmid']}" if e.get("pmid") else None) if x) or "not named"
        lines.append(f"| {e['compound']} | {', '.join(e['diseases']) or 'n/a'} | {_cell(trial)} | "
                     f"{_cell(_stated(e) + e['note'])} | {_cell(e['source'])} ({_cell(e['found_by'].split(':')[0])}) | "
                     f"{_cell(_held_now(e))} |")
    return lines


def render(results: dict) -> str:
    cov, by, units = results["coverage"], results["by_policy"], results["units"]
    ranked, left, none = cov["ranked"], cov["route_left"], cov["no_route_left"]
    ids = [p["id"] for p in results["policies"]]
    held, checks, kb = results["holdout"], results["checks"], results["knowledge_base"]
    hand = results["hand_set"]
    other = left["null"] + left["harm"]
    every_other = ranked["null"] + ranked["harm"]
    selection = results.get("selected_because_a_route_existed") or {}
    marked_units = {f"{r['compound']}|{d}" for r in selection.get("records") or () for d in r["diseases"]}
    lines: list[str] = []
    add = lines.append
    add("# Backtest: do the ranker's indirect routes predict what human trials found?")
    add("")
    add(f"Generated by `scripts/atlas/eval/backtest.py` (run `{results['label']}`). The numbers are those of "
        "`backtest_report.json` beside this file; do not edit either by hand.")
    add("")
    if results.get("limited_to_first_units"):
        add(f"**This is a dry run on the first {results['limited_to_first_units']} units by name, not the backtest.**")
        add("")
    add("A *unit* is a (compound, disease) pair for which the knowledge base holds a direct human result. For each unit "
        "the result is hidden, the ranker is run on what is left, and the score it derives from the remaining routes is "
        "compared with what the trial found. The label is the record's own: *benefit* is a protective link of a "
        "human-trial tier, *harm* a harmful one, *null* a `HumanNull`, and *mixed* a pair whose records disagree.")
    add("")
    add("## What was found")
    add("")
    for text in findings(results):
        add(f"- {text}")
    add("")

    add("## Class balance")
    add("")
    add("Stated before any figure because it bounds all of them.")
    add("")
    add("| label | units | of them run | compounds of the run units | units with a route left after the hold-out |")
    add("|---|---:|---:|---:|---:|")
    for label in LABELS:
        add(f"| {label} | {units['by_label'][label]} | {ranked[label]} | {ranked['compounds_by_label'][label]} | "
            f"{left[label]} |")
    add(f"| all | {units['total']} | {ranked['units']} | {ranked['compounds']} | {left['units']} |")
    add("")
    if units["not_runnable"]:
        add(f"- {_plural(len(units['not_runnable']), 'unit')} cannot be asked of the ranker (the disease has no candidate "
            f"pool, or the compound is not in it): "
            + "; ".join(f"{u['unit'].replace('|', ' / ')} ({u['label']})" for u in units["not_runnable"][:10])
            + ("; ..." if len(units["not_runnable"]) > 10 else "") + ".")
    add(f"- {_of(ranked['benefit_approval_only'], ranked['benefit'])} benefit labels are approvals: an indication link "
        f"at a human-trial tier whose reference cites no outcome study. They record that the drug is accepted for the "
        f"condition, not that a recorded trial showed fewer disease events. {ranked['benefit_outcome_cited']} benefit "
        f"labels cite an outcome study; {left['benefit_outcome_cited']} of those have a route left.")
    add(f"- The knowledge base holds {kb['human_nulls']} `HumanNull` records. With the harm links they give "
        f"{_plural(every_other, 'null or harm unit')} from {_plural(ranked['other_compounds'], 'compound')}, and "
        f"{_plural(ranked['mixed'], 'mixed unit')} whose records disagree with each other (all listed one by one below).")
    add(f"- Units are not independent: {ranked['compounds']} compounds give {ranked['units']} units, and one study can "
        f"grade several disease nodes of one compound ({units['outcome_studies']} distinct PMIDs are cited by all the "
        f"units together). The intervals below resample whole compounds for that reason.")
    add(f"- The share of benefit among the units "
        f"({_pct(ranked['benefit'] / ranked['units'] if ranked['units'] else None)}) is a property of how the records "
        f"were collected (a direct human result is recorded mostly where a drug was approved), not an estimate of how "
        f"often a drug with such routes works.")
    add("")

    add("## What was run")
    add("")
    add(f"- **Knowledge base.** The atlas stack as `rank_atlas` loads it ({len(kb['files'])} files, sha256 "
        f"`{kb['stack_sha256'][:12]}` over their text): {kb['links']:,} `Effect` links, {kb['human_nulls']} `HumanNull` "
        f"records, {kb['evidence_ids']:,} `EvidenceId` rows, {kb['pools']} candidate pools.")
    add(f"- **Units.** Every pair with a direct `Effect <compound> <disease>` link of a human-trial tier or a "
        f"`HumanNull`: {units['total']} units over {units['diseases']} diseases, {units['ranked']} of them run"
        + (f" ({len(units['not_runnable'])} cannot be asked of the ranker and are listed in the JSON)"
           if units["not_runnable"] else "")
        + ". Nothing was sampled: a held-out request took about 1.1 s when it was timed for the plan, so all of them "
          "fit in about five minutes with six requests in flight, against the 30 minutes allowed.")
    indirect = held["same_study_indirect_links"]
    add(f"- **Hold-out.** For a unit, the copy of the knowledge base the ranker loads lacks: every direct link from the "
        f"compound to the disease or a subtype of it (any tier, since each would be a direct route of the request), its "
        f"`HumanNull` records there, and every other link that rests on a study one of those records rests on (the same "
        f"`EvidenceId`, or a reference citing the same PMID). Summed over the units that is {held['links_hidden']:,} direct "
        f"links and {held['nulls_hidden']} nulls hidden (a record under a subtype is hidden for the parent's unit too). In {held['units_with_same_study_links']} units the same-study "
        f"rule removed further links ({held['same_study_links']:,} in all): {held['same_study_links'] - indirect:,} to "
        f"another disease (an approval id is shared by all of a compound's indications) and {indirect} to a biomarker "
        f"or a gene"
        + (", every one of them a link of the unit's own compound" if not held["same_study_links_of_another_compound"]
           else f"; {held['same_study_links_of_another_compound']} belong to another compound")
        + f". Those {indirect} are the leak the rule exists for, a link that rests on the hidden trial itself; they "
          f"fall in {held['units_with_same_study_indirect_links']} units, {held['of_those_no_route_left']} of which "
          f"then had no route left. The filtered files are written to a temporary folder and passed through "
          f"`rank_atlas(..., kb_files=...)`; no file of the repository is changed.")
    add(f"- **Requests.** A request is for one sex, so each unit is asked once per sex that has PC groups, with every PC "
        f"group of that sex and every window, restricted to the unit's compound: {results['requests']['total']:,} "
        f"requests, {len(results['requests']['errors'])} refused or failed. The sexes differ only in which mechanisms "
        f"their PC rows make relevant, and a unit's routes are the union over them"
        + (" (here every request of a unit gave the same routes)" if not checks["sex_specific_routes"]
           else f" ({checks['sex_specific_routes']} routes were seen by one sex only)") + ".")
    add("- **Prediction.** The protective value, the harmful value and the score (protective minus harmful) that the "
        "contract's read-out gives the remaining routes: mechanism and biomarker routes, and the animal lifespan route "
        "where the ranker counts it (the disease is a cause of death in a PC row). A unit with no route left in the "
        "score has no prediction; where a figure needs one it is scored 0, and the figure says so.")
    add("- **Rule sets.** `legacy` is the engine's own default. Every other rule set values the same recorded routes "
        "again in Python (`pln_chat/core/atlas_tv.py`), so all of them see the same routes and differ only in the truth "
        "values:")
    for p in results["policies"]:
        add(f"  - `{p['id']}`" + (f": {p['note']}" if p.get("note") else ""))
    add("  Their formulas are in `pln_chat/core/tv_policy.py` and under `policies` in the JSON.")
    add("")

    add("## Headline per rule set")
    add("")
    add("AUC is the chance that a benefit unit scores above a null or harm unit, a tie counting one half: 0.5 is no "
        f"separation, 1.0 perfect, below 0.5 the wrong way round. Intervals are percentile intervals over "
        f"{results['bootstrap_draws']:,} resamples of whole compounds (a resample that draws no null or harm unit is "
        f"left out).")
    add("")
    add("| rule set | AUC, units with a route left | 95% interval | benefit / null or harm units | null or harm units "
        "scored above 0 | median score, benefit / null or harm | AUC, every unit (no route left = 0) | AUC, benefit "
        "labels that cite an outcome study |")
    add("|---|---:|---|---:|---:|---|---:|---:|")
    for pid in ids:
        c = by[pid]["comparisons"]
        main, every, cited = c["route_left"], c["all_units"], c["route_left_outcome_cited"]
        o, b = by[pid]["other_scores"], by[pid]["benefit_scores"]
        add(f"| `{pid}` | {_f(main['auc'], 2)} | {_iv(main['interval'])} | {main['benefit']} / {main['other']} | "
            f"{o['above_zero']} of {o['n']} | {_f(b['median'], 4)} / {_f(o['median'], 4)} | "
            f"{_f(every['auc'], 2)} ({_iv(every['interval'])}) | {_f(cited['auc'], 2)} ({_iv(cited['interval'])}; "
            f"{cited['benefit']} / {cited['other']}) |")
    add("")
    common = cov.get("legacy_most_common_score")
    if common and left["units"]:
        add(f"- Scores tie heavily. Under `legacy`, {_of(common['units'], left['units'])} units with a route left have "
            f"the same score, {_f(common['score'], 4)}, and the {left['units']} units take "
            f"{by['legacy']['distinct_scores']} distinct scores: most units have a single route built from the same "
            f"hand-set link values.")
    if every_other and ranked["benefit"] and other / every_other > left["benefit"] / ranked["benefit"]:
        add(f"- \"Every unit\" counts a unit with no route left as a score of 0. It is lower because a null or harm unit "
            f"kept a route more often ({_of(other, every_other)}) than a benefit unit "
            f"({_of(left['benefit'], ranked['benefit'])}).")
    else:
        add("- \"Every unit\" counts a unit with no route left as a score of 0.")
    add("")
    add("The same AUC with the comparison changed (AUC, interval, benefit / other units):")
    add("")
    add("| rule set | mixed units counted with the nulls | benefit against null only | benefit against harm only |")
    add("|---|---|---|---|")
    for pid in ids:
        c = by[pid]["comparisons"]
        cells = []
        for name in ("route_left_mixed_as_null", "route_left_benefit_vs_null", "route_left_benefit_vs_harm"):
            x = c[name]
            cells.append(f"{_f(x['auc'], 2)} ({_iv(x['interval'])}; {x['benefit']} / {x['other']})")
        add(f"| `{pid}` | " + " | ".join(cells) + " |")
    add("")

    lines.extend(render_registry(results))

    add("## The units that are not a plain benefit, one by one")
    add("")
    add("With so few, the list says more than any summary. \"Benefit units below\" is the share of the benefit units "
        "with a route left whose score is lower (a tie counting one half): near 0% would be right for a null or a harm."
        + (" The last column marks a record that the outcome snapshot says was entered because the compound had a "
           "surrogate route." if marked_units else ""))
    add("")
    add("| unit | label | study (PMID) | left after the hold-out | `legacy` score | benefit units below | entered "
        "because a route existed |")
    add("|---|---|---|---|---:|---:|---|")
    for e in results["other_units"]:
        if e["status"] == "route":
            what = "; ".join(f"{name}: {direction}" for name, direction in e["patterns"].items())
        elif e["animal_named_only"]:
            what = "no route in the score (animal lifespan data only, not counted for this disease)"
        else:
            what = "no route"
        legacy = e["scores"]["legacy"]
        add(f"| {e['compound']} / {e['disease']} | {e['label']} | {', '.join(e['pmids']) or 'n/a'} | {_cell(what)} | "
            f"{_f(legacy['score'], 4) if e['status'] == 'route' else 'n/a'} | {_pct(legacy['benefit_units_below'])} | "
            f"{'yes' if e['unit'] in marked_units else ''} |")
    add("")
    with_route = [e for e in results["other_units"] if e["status"] == "route"]
    if with_route:
        add("Benefit units below, under each rule set, for those that kept a route:")
        add("")
        add("| unit | " + " | ".join(f"`{pid}`" for pid in ids) + " |")
        add("|---|" + "---:|" * len(ids))
        for e in with_route:
            add(f"| {e['compound']} / {e['disease']} ({e['label']}) | "
                + " | ".join(_pct(e["scores"][pid]["benefit_units_below"]) for pid in ids) + " |")
        add("")
    graded = [e for e in with_route if e["label"] in ("null", "harm")]
    unmarked = [e for e in graded if e["unit"] not in marked_units]
    if marked_units and unmarked and len(unmarked) < len(graded):
        below = [e["scores"][pid]["benefit_units_below"] for e in unmarked for pid in ids]
        names = ", ".join(f"{e['compound']} / {e['disease']}" for e in unmarked)
        shared = sorted({name for e in unmarked for name in e["patterns"]})
        text = (f"- The {_plural(len(unmarked), 'null or harm unit')} with a route left that were not entered on account "
                f"of a route ({names}) have between {_pct(min(below))} and {_pct(max(below))} of the benefit units below "
                f"them, over all rule sets.")
        pattern = next((p for p in results["patterns"] if [p["pattern"]] == shared and p["hand_set"]), None)
        if pattern:
            text += (f" Their only route is {pattern['pattern']}, whose hand-set value is "
                     f"{_f(pattern['hand_set']['value_median'], 3)} at the median: a unit with this route alone sits at "
                     f"that place in the order whatever its trial found, so the low place is the pattern's, not a sign "
                     f"that the route foresaw the trial.")
        add(text)
        add("")

    add("## Agreement by score bin")
    add("")
    add("A score above zero predicts benefit and one below zero harm. \"Agrees\" counts benefit units with a score above "
        "zero and harm units with a score below zero; a null trial found no direction, so no score agrees with it. "
        "Mixed units are shown and left out of the share. Over the units with a route left:")
    add("")
    add("| rule set | sign agrees with the trial | 95% interval |")
    add("|---|---|---|")
    for pid in ids:
        a = by[pid]["sign_agreement"]
        add(f"| `{pid}` | {_of(a['agree'], a['n'])} | {_iv(a['interval'])} |")
    add("")
    add("By bin. The bins are the same for every rule set and were fixed before any result was seen; empty bins are "
        "omitted, and the bin `0` is the units with no route left.")
    for pid in ids:
        add("")
        add(f"`{pid}`")
        add("")
        add("| score | units | benefit | null | harm | mixed | agrees | 95% interval | mean stated protective strength |")
        add("|---|---:|---:|---:|---:|---:|---|---|---:|")
        for b in by[pid]["bins"]:
            if not b["units"]:
                continue
            n = b["benefit"] + b["null"] + b["harm"]
            none_said = b["bin"] == "0"
            add(f"| {b['bin']} | {b['units']} | {b['benefit']} | {b['null']} | {b['harm']} | {b['mixed']} | "
                f"{'no prediction' if none_said else _of(b['agree'], n)} | "
                f"{'n/a' if none_said else _iv(b['interval'])} | {_f(b['protective_strength_mean'], 3)} |")
    add("")

    add("## Stated strength against observed outcome")
    add("")
    add("The plan asks whether a stated 0.7 turns out right 70% of the time. The stated strength here is that of the "
        "protective conclusion the score reads; the observed share is how many of those units were a benefit.")
    add("")
    add("| rule set | units with a protective conclusion | mean stated strength | mean stated confidence | observed "
        "share of benefit | 95% interval |")
    add("|---|---:|---:|---:|---:|---|")
    for pid in ids:
        c = by[pid]["calibration"]
        add(f"| `{pid}` | {c['n']} | {_f(c['protective_strength_mean'], 3)} | {_f(c['protective_confidence_mean'], 3)} | "
            f"{_pct(c['observed_benefit_share'], 1)} | {_iv(c['interval'], 3)} |")
    add("")
    stated = [by[pid]["calibration"] for pid in ids if by[pid]["calibration"]["n"]]
    if stated:
        if len({(c["n"], c["benefit"]) for c in stated}) == 1:
            add("- The observed share is the same in every row because every rule set values the same routes.")
        if all(c["observed_benefit_share"] > c["protective_strength_mean"] for c in stated):
            add("- It is above every stated strength, and that says nothing about the strengths: it is the share of "
                "benefit labels among the units, set by how the records were collected. A strength can be checked "
                "against outcomes only on a set where a failure had the same chance of being recorded as a success.")
        add("- The two numbers also grade different things. A link strength in this knowledge base grades the size of an "
            "effect (the hazard-ratio rule of the contract, with a floor of 0.5 for a link that has no usable ratio); "
            "the observed share counts how often the direction was right.")
    add("")

    add("## Route patterns")
    add("")
    add("A pattern is the kinds of node along a route. A pattern's direction for a unit is the sign of the score its "
        "own routes give under the default read-out. It *pointed the way the trial went* when it was protective and the "
        "label is benefit, or harmful and the label is harm; a null trial went no way, so a pattern that points anywhere "
        "misses it. Mixed units are left out. The animal lifespan pattern is listed twice: where the ranker counts it, "
        "and where it only reports it (there the direction is what it would have said).")
    add("")
    add(f"| pattern | units where it was left | pointed protective / harmful | pointed the way the trial went | 95% "
        f"interval | the same as a share of all {ranked['units']} units | benefit labels among its units | null or harm "
        f"units it called protective | units whose label cites an outcome study |")
    add("|---|---:|---|---|---|---:|---:|---|---|")
    for p in results["patterns"]:
        d, cited = p["direction"], p["outcome_cited"]
        add(f"| {p['pattern']} | {p['units']} ({_pct(p['share_of_units'])}) | {d['protective']} / {d['harmful']}"
            + (f" ({d['undecided']} undecided)" if d["undecided"] else "")
            + f" | {_of(p['hits'], p['labelled'])} | {_iv(p['interval'])} | {_pct(p['hits_share_of_all_units'], 1)} | "
              f"{_pct(p['benefit_share'], 1)} | {p['other_called_protective']} of {p['other']} | "
              f"{_of(cited['hits'], cited['n'])} |")
    add("")
    if cov["no_route_but_animal_evidence_named"]:
        add(f"- In {cov['no_route_but_animal_evidence_named']} further units the ranker names animal lifespan evidence "
            f"as its reason for not scoring the compound and reports no route, so those units are in neither animal row.")
        add("")
    for p in results["patterns"]:
        if not p.get("by_node"):
            continue
        add(f"The pattern {p['pattern']} by the node in the middle (a unit with routes through two nodes is in both "
            f"rows):")
        add("")
        add("| node | units | benefit | null | harm | mixed | pointed the way the trial went | 95% interval |")
        add("|---|---:|---:|---:|---:|---:|---|---|")
        for n in p["by_node"]:
            c = n["by_label"]
            add(f"| `{n['node']}` | {n['units']} | {c['benefit']} | {c['null']} | {c['harm']} | {c['mixed']} | "
                f"{_of(n['hits'], n['labelled'])} | {_iv(n['interval'])} |")
        add("")
        worst = min((n for n in p["by_node"] if n["labelled"]),
                    key=lambda n: (n["hit_share"], -n["labelled"], n["node"]), default=None)
        if worst and worst["hits"] < worst["labelled"]:
            behind = [e for e in results["other_units"] if e["label"] in ("null", "harm")
                      and worst["node"] in (e.get("via") or {}).get(p["pattern"], ())]
            entered = [e for e in behind if e["unit"] in marked_units]
            if entered:
                add(f"- Of the {_plural(len(behind), 'null or harm unit')} behind `{worst['node']}`, {len(entered)} "
                    f"{'is a record' if len(entered) == 1 else 'are records'} entered because that route existed (the "
                    f"list above), so the row shows errors that were looked for, not an error rate.")
                add("")
    k_default = f"{tvp.BETA_VARIANCE_K:g}"
    add("The measured value beside the hand-set one. The measured strength is the share above; its count gives a "
        f"confidence by c = n / (n + k), shown for k = 1 (lib_pln) and k = {k_default} (the `beta_variance` default). "
        "The hand-set value is what the default rule set gives the same routes: the product of the link strengths, and "
        f"the product of the link confidences times {_f(hand['discount_used_by_the_engine'], 2)} per extra hop.")
    add("")
    add(f"| pattern | measured strength (hits / units) | confidence of that count, k = 1 / k = {k_default} | hand-set "
        "route strength, median | hand-set route confidence, median | of which the per-hop discount | routes |")
    add("|---|---|---|---:|---:|---:|---:|")
    for p in results["patterns"]:
        h, conf = p["hand_set"], p["confidence_of_count"]
        if not h:
            continue
        add(f"| {p['pattern']} | {_f(p['hit_share'], 3)} ({p['hits']} / {p['labelled']}) | "
            f"{_f(conf['k=1'], 3)} / {_f(conf[f'k={k_default}'], 3)} | {_f(h['strength_median'], 3)} | "
            f"{_f(h['confidence_median'], 3)} | {_f(h['hop_discount_factor'], 3)} ({h['hops']} links) | {h['routes']} |")
    add("")
    add("Where the hand-set numbers of each pattern come from, link by link (source and evidence tier, the share of the "
        "pattern's routes that use it, median strength and confidence). The translation constants are the second and "
        "third links of the animal lifespan pattern:")
    add("")
    for p in results["patterns"]:
        h = p["hand_set"]
        if not h:
            continue
        add(f"- {p['pattern']}")
        for link in h["links"]:
            add(f"  - link {link['hop']}" + (f" ({link['joins']})" if link.get("joins") else "")
                + f": {link['source']}, tier {link['tier'] or 'none'}, {_pct(link['share'])} of routes: strength "
                  f"{_f(link['strength_median'], 3)}, confidence {_f(link['confidence_median'], 3)}")
    add("")
    labelled = [p for p in results["patterns"] if p["labelled"] and p["hand_set"]]
    if labelled:
        if all(p["hit_share"] > p["hand_set"]["strength_median"] for p in labelled):
            add("- Every measured share is above the hand-set strength of its pattern, and none can replace it. A share "
                "is the chance that a unit was a benefit given that the pattern called it protective, and nearly every "
                "unit is a benefit however it is called: compare each share with the benefit labels among the same units "
                "in the first table.")
        small = [p for p in labelled if p["labelled"] < 30]
        if small:
            add("- " + "; ".join(f"{p['pattern']} rests on {_plural(p['labelled'], 'unit')}" for p in small)
                + ": too few to measure anything.")
        add(f"- The per-hop discount ({_f(hand['discount_used_by_the_engine'], 2)}) multiplies every route of one "
            "length by the same factor, so it cannot change the order of units within a pattern; it only moves patterns "
            "of different length against each other.")
        if "uptake_v1" in by and "legacy" in by:
            a, b = by["legacy"]["comparisons"]["route_left"], by["uptake_v1"]["comparisons"]["route_left"]
            add("- `uptake_v1` at its lower end values one route as the product of its link strengths and confidences "
                "with no per-hop discount, so `legacy` against `uptake_v1` is the comparison with and without the "
                f"discount: AUC {_f(a['auc'], 2)} ({_iv(a['interval'])}) against {_f(b['auc'], 2)} "
                f"({_iv(b['interval'])}).")
    add("")

    negatives = results["candidate_negatives"]
    pooled = [e for e in negatives["entries"] if e["pools"]]
    unpooled = [e for e in negatives["entries"] if not e["pools"]]
    add("## Candidate negatives to add")
    add("")
    add("Trials that the repository's own snapshots and source notes describe as null, failed or harmful, and that the "
        "knowledge base does not hold as a null or harm record for that compound and disease. Nothing was looked up for "
        "this list and no result was typed in: each row says where the statement is, and the wording and figures are "
        "the source's. They are candidates for a curator, not records: several are secondary endpoints, combinations or "
        "results stated without a two-sided interval, which is why they were not recorded.")
    add("")
    if pooled:
        add("Compounds that are in a candidate pool:")
        add("")
        lines.extend(_negatives_table(pooled))
        add("")
    if unpooled:
        add("Named in the same notes, but the compound is in no candidate pool (it would have to be added first):")
        add("")
        lines.extend(_negatives_table(unpooled))
        add("")
    add(f"- How the list was made: {negatives['method']}. A pointer names where a note is; its row is dropped when the "
        "note no longer names the compound, the trial and the outcome area.")
    for text in negatives["missing"]:
        add(f"- Not found: {text}.")
    if negatives.get("already_recorded"):
        add(f"- Left out because the knowledge base already grades the pair as null, harm or mixed: "
            f"{'; '.join(negatives['already_recorded'])}.")
    add("")

    add("## Limits")
    add("")
    add(f"- **Too few negatives.** {_plural(other, 'null or harm unit')} with a route left, from "
        f"{_plural(left['other_compounds'], 'compound')}. For an AUC near 0.5 the standard error is about "
        f"0.29 / sqrt(m) for m independent null or harm units when benefit units are plentiful, so a 95% interval of "
        f"plus or minus 0.10 needs about {needed_for_half_width(0.10)} of them with a route left, and plus or minus 0.05 "
        f"about {needed_for_half_width(0.05)}.")
    if selection.get("records"):
        add(f"- **The negatives were chosen by looking at the routes.** {len(selection['records'])} null or harm records "
            f"of `data/atlas/outcomes_risks.json` carry the note \"{selection['marker']}\": they were entered because "
            f"the compound had, or would have had, a surrogate route. "
            f"{len(selection.get('units_with_a_route_left') or ())} of the {other} null or harm units with a route left "
            f"are among them.")
    add(f"- **The positives are mostly approvals.** {_of(ranked['benefit_approval_only'], ranked['benefit'])} benefit "
        f"labels cite no outcome study. An approval for a condition that a biomarker defines (blood pressure, LDL, "
        f"HbA1c) is not independent of a route through that biomarker: the class estimate that gives a compound its "
        f"biomarker link is applied to the compounds the knowledge base holds as approved for that condition "
        f"(`scripts/atlas/build_risk_layers.py`).")
    add(f"- **Most units leave nothing to score.** {_of(none['units'], ranked['units'])} units have no route left in the "
        f"score, so the backtest speaks only for the {left['units']} that do.")
    longest = max((p for p in results["patterns"] if p["hand_set"]), key=lambda p: p["hand_set"]["hops"], default=None)
    if longest:
        add(f"- **The long routes are hardly tested.** The longest pattern, {longest['pattern']} "
            f"({longest['hand_set']['hops']} links), is left in {_plural(longest['units'], 'unit')}. Such routes order "
            f"the compounds that have no human result, and the per-hop discount matters most there, where this backtest "
            f"has almost no data.")
    add(f"- **A null is not a harm and not a proof of no effect.** A null label is a record of one study that found no "
        f"difference; an approval can stand on another endpoint or population than a null of the same compound "
        f"(the {_plural(ranked['mixed'], 'mixed unit')}).")
    add("- **Only the truth values vary.** Every rule set values the same recorded routes; which routes exist, which "
        "are counted and which are dropped is the engine's and is the same in every row.")
    add("- **The label is the knowledge base's own reading** of each record (the sign and tier of a link, the presence "
        "of a `HumanNull`). The backtest did not re-read any trial.")
    add("")

    add("## Checks")
    add("")
    parity = results["parity"]
    difference = ("no difference at 9 decimals" if not parity["max_abs_difference"]
                  else f"largest difference {parity['max_abs_difference']:.1e}")
    add(f"- Read-out parity: the Python read-out with `legacy` against the engine's own score and both side values, on "
        f"every scored request: {difference} (tolerance {parity['tolerance']:.0e}): "
        f"{'ok' if parity['ok'] else 'FAILED'}.")
    add(f"- Hold-out: direct routes left {checks['direct_routes_left']}, human nulls left {checks['nulls_left']}, routes "
        f"dropped for a null's study {checks['dropped_routes']}, requests whose disease targets differ from the "
        f"hold-out's {checks['targets_differ']}, candidate names resolved to another symbol {checks['unresolved']}, "
        f"`EvidenceId` warnings {checks['evidence_id_warnings']}, animal papers that are a hidden study "
        f"{checks['animal_papers_of_hidden_studies']}, requests refused or failed "
        f"{len(results['requests']['errors'])} (all must be 0): {'ok' if checks['ok'] else 'FAILED'}.")
    add("- Neither this file nor the JSON holds a time stamp or a duration: a second run on the same knowledge base "
        "writes the same bytes.")
    add("")
    return "\n".join(lines)


# ── command line ─────────────────────────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--label", default=DEFAULT_LABEL, help="run directory under docs/atlas_pln/eval/runs/")
    ap.add_argument("--reuse", action="store_true", help="read the runs stored by an earlier run of this label")
    ap.add_argument("--workers", type=int, default=DEFAULT_WORKERS, help="requests in flight (1 = in this process)")
    ap.add_argument("--samples", type=int, default=DEFAULT_SAMPLES, help="draws per route of the `sampled` check")
    ap.add_argument("--draws", type=int, default=BOOTSTRAP_DRAWS, help="bootstrap resamples per interval")
    ap.add_argument("--limit", type=int, default=None, help="only the first N units by name (a dry run, marked as one)")
    ap.add_argument("--data-dir", default=None, help="take the atlas data files from this directory")
    ap.add_argument("--drugage", default=None, help="the DrugAge file (default build/drugage_etl.metta)")
    ap.add_argument("--report", default=str(REPORT))
    ap.add_argument("--json", default=str(RESULTS))
    ap.add_argument("--runs-dir", default=str(RUNS_DIR))
    ap.add_argument("--trial-outcomes", nargs="?", const=str(TRIAL_OUTCOMES), default=None, metavar="FILE",
                    help="add the trial outcomes drawn from the registry as extra units, held out the same way "
                         f"(default file: {TRIAL_OUTCOMES.relative_to(REPO)})")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if args.limit and (Path(args.report) == REPORT or Path(args.json) == RESULTS):
        print("a dry run (--limit) does not overwrite the report: give --report and --json", file=sys.stderr)
        return 2
    results = run(args.label, reuse=args.reuse, workers=args.workers, samples=args.samples, runs_dir=Path(args.runs_dir),
                  limit=args.limit, data_dir=Path(args.data_dir) if args.data_dir else None,
                  drugage_source=Path(args.drugage) if args.drugage else None, draws=args.draws,
                  trial_outcomes=Path(args.trial_outcomes) if args.trial_outcomes else None)
    if not results["units"]["ranked"]:
        print("no unit was ranked", file=sys.stderr)
        return 2
    dump_json(Path(args.json), results)
    Path(args.report).write_text(render(results), encoding="utf-8")
    left = results["coverage"]["route_left"]
    print(f"wrote {args.report} and {args.json} ({results['units']['ranked']} units, {left['units']} with a route left)")
    failed = [name for name in ("parity", "checks") if not results[name]["ok"]]
    if failed:
        print(f"FAILED: {', '.join(failed)} (see the Checks section of the report)", file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
