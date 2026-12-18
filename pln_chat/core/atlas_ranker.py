"""The atlas ranker: candidate interventions for one risk area, ranked by PLN truth values, each with its routes and evidence.

What it answers (docs/atlas_pln/CONTRACT.md)
--------------------------------------------
ALIS sends, for one risk, the disease, the sex, the contributing LinAge2 PC groups (strongest first) and optionally the risk
window. The ranker returns the candidates of the disease's pool (`CandidateFor`), each scored by the ONE read-out rule of the
contract:

* the relevant mechanisms are the `PCMechanism` of the given PC groups in the given window plus `UnspecifiedWindow` (the rows
  whose window ALIS's transcription of the LinAge2 table leaves unspecified; every window when none is given);
* the relevant biomarkers are those whose defining condition (`BiomarkerRelevance <biomarker> <condition>`,
  atlas_biomarkers_cvd.metta, and atlas_layers_risks.metta for the other risk areas) the requested PC rows list, as a
  `PCAssociatedDisease` or a `PCMechanism`;
* a route counts when it ends at the disease or a subtype (`Inheritance <subtype> <disease>`) and either passes through a
  relevant mechanism or a relevant biomarker, or is a direct compound -> disease link;
* the routes are conclusions of the existing `pln` chainer (core/pln_chainer.py: patham9's `PLN.Derive` on PeTTa, the same
  encoding, the same completeness test and queue schedule; no second chainer);
* stamp-disjoint routes of one sign are combined by lib_pln's own `Truth_Revision`, evaluated by the library in the PeTTa
  child (`atlas-combine` in atlas_ranking.metta); a route that shares an evidence unit with one already taken is left out
  (routes that share a link, or a study two links restate, are not independent evidence), so the best of them stands. A
  unit is a link's evidence id, the links named by one `(EvidenceId <from> <to> "<study>")` study counting as one unit. "Best" is the rank-score convention, s * c (ties:
  higher confidence, fewer hops, the stamp);
* the value of a side (protective = Neg, harmful = Pos) is the larger of its best single route's s * c and its revised
  conclusion's s * c (`atlas-side-value`): Truth_Revision averages strengths, so revising in a weaker route could otherwise
  lower a side below what its strongest route alone gives;
* human null outcome evidence (`HumanNull <compound> <disease or subtype> "<pmid>" <tier>`, 2026-11-29, workstream G) is a
  truth value on the protective side, strength 0.0 at its tier's confidence, with an evidence unit of its own (its PMID; shared
  only with a link that rests on the same study). It revises each protective conclusion (the best route and the revision) it
  is stamp-disjoint from, by lib_pln's Truth_Revision (`atlas-revise-nulls`), and the protective value is the larger s * c of
  the two results, so a null only lowers the protective side. `supportive_value` is the value before the nulls; the harmful
  side never sees a null. A null shares its unit with a direct route resting on the same trial (that route is not revised
  against it), and a protective SURROGATE route (through a `Biomarker_` node) resting on the null's study is dropped before
  the read-out (`dropped_routes`): the study measured the outcome directly and found none;
* score = protective value - harmful value (`atlas-score`, evaluated by the engine). Neg = protective (lowers the disease).

Animal lifespan evidence (DrugAge, folded per paper by ontology/drugage_fold.py through the chainer's own lift) is reported per
item as its own block (`animal_lifespan`). The pooled conclusion is an animal fact: it reaches Mortality only through an explicit
animal -> human translation hop, `AnimalLifespan -> Lifespan` (`atlas-translation` in atlas_ranking.metta: strength 1.0, the
confidence of AnimalStudies_Replicated when any of the candidate's rows is in a vertebrate, else AnimalStudies_Single), then the
knowledge base's `Lifespan -> Mortality`. It enters the score only when the disease is a cause of death in one of the requested
PC rows (`PCCauseOfDeath <pc> <window> <disease>`): its Mortality conclusion then counts as one more route of its sign (it is
stamp-disjoint from every disease route: its evidence ids are its own). The output says which (`in_score`).

Python assembles the facts, prunes the graph and calls the engine; it does not decide the order. The order is the engine's
score; Python sorts by it (ties by name).

Control
-------
The real graph is hundreds of links, so the library's control binds. Per candidate the graph is PRE-FILTERED to the links that
can lie on a counted route (reachable from the candidate, and on a walk through a relevant mechanism to a target, or a direct
link to a target, or the candidate's DrugAge lift and `Lifespan -> Mortality`). The planner (`pln_chainer.plan_sources`) then
refuses, in milliseconds, a candidate whose walks cannot fit the largest queue, and the whole request when the modelled time is
over 80 percent of its budget. Each derivation reports `complete` (task queue empty, belief queue below K - 1) or `partial`.
`engine.complete` is true only when every candidate's derivation was complete and none was refused; a request with
`require_complete` (the default) FAILS rather than return an incomplete ranking. With `require_complete=false` a refused or
failed candidate is listed in `not_scored` with the reason; a `partial` one stays in `items`, scored from the routes it
derived and marked `complete: false`; `engine.complete` is false.

Runtime
-------
The ranker always runs on PeTTa with the pln chainer, for its own run only: it asks `metta_runtime.get_runtime()`
directly and builds its own `ChainSettings`; it never reads or changes `PLN_CHAINER`, so every other route keeps
the global defaults. When PeTTa is not available it fails (`petta_unavailable`, 503); there is no fallback to legacy numbers.

Nothing here imports janus or PeTTa: the work in the child is an `after_load` step (`AtlasStep`), like `pln_chainer.ChainStep`.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Iterable, Optional, Sequence

from core import pln_chainer as pc
from core import pln_trace
from core.atlas_evidence import norm_label
from core.study_ids import cited_pubmed, cites, pubmed_id, study_id, study_key

__all__ = [
    "RANKER_VERSION", "AtlasError", "AtlasRequest", "AtlasStep", "rank_atlas", "rank_atlas_outcome", "prune_links",
    "assemble_application", "engine_text", "PROVENANCE_HEADS", "read_stack",
    "kb_version", "load_order", "assemble_kb", "rank", "apply_tier_overrides", "effect_sources", "default_settings", "WINDOWS",
    "study_id", "ONE_PAPER_SEMANTICS",
]

RANKER_VERSION = "atlas-ranker/1"
#: risk_window -> the window symbols whose rows count
#: (UnspecifiedWindow: the rows whose window ALIS's transcription leaves unspecified, not verified against Supplementary
#: Table 5; workstream A's addition; counting them for either window is an assumption)
WINDOWS: dict[Optional[str], tuple[str, ...]] = {"early": ("EarlyWindow", "UnspecifiedWindow"),
                                                 "late": ("LateWindow", "UnspecifiedWindow"),
                                                 None: ("EarlyWindow", "LateWindow", "UnspecifiedWindow")}
#: \Z, not $: `$` also matches before a trailing newline, and no request string reaches MeTTa unless it matched one of these
PC_GROUP_RE = re.compile(r"^PC([1-9][0-9]?)([MF])\Z")
SYMBOL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,120}\Z")
#: a candidate name as a caller sends it (free text; core/atlas_names.py turns it into a symbol or reports it)
MAX_CANDIDATE_CHARS = 200
MAX_CANDIDATES = 200
#: an audit request scores every name it is sent (and may look some up), so it takes fewer
MAX_AUDIT_CANDIDATES = 100
#: evidence categories that name human trials (epistemic_calibration.metta); a direct compound -> disease link whose source is
#: one of them, and not an FDA label, is `human_trial` (protective) or `human_trial_harm` (harmful) in `evidence_kinds`
HUMAN_TRIAL_CATEGORIES = frozenset({"RCT_Human", "MultipleHumanTrials", "SingleHumanTrial"})
#: evidence categories of human observational studies: a direct link with one is `human_cohort` / `human_cohort_harm`
HUMAN_COHORT_CATEGORIES = frozenset({"Epidemiological"})
LABEL_SOURCES = frozenset({"FDALabel"})
LIFESPAN, MORTALITY = "Lifespan", "Mortality"
#: a route through a node with this prefix is a surrogate route (atlas_biomarkers_cvd.metta, atlas_layers_risks.metta); one resting on the study of a
#: human null on the disease is dropped (the direct outcome result supersedes the surrogate inference)
BIOMARKER_PREFIX = "Biomarker_"
#: the node a candidate's pooled DrugAge conclusion reaches; the translation hop takes it on to Lifespan (atlas_ranking.metta)
ANIMAL_LIFESPAN = "AnimalLifespan"
TRANSLATION_SOURCE = "AnimalToHumanTranslation"
#: the knowledge base's definitional Lifespan -> Mortality bridge (drugage_calibration.metta, stv 1.0 1.0): the one link that
#: may carry c = 1 (a route through it has the confidence of its other links; lib_pln's Truth_Revision never sees c = 1)
DEFINITIONAL_BRIDGES = frozenset({(LIFESPAN, MORTALITY)})
#: the command that writes build/drugage_etl.metta (git-ignored; the service reads the candidates' DrugAge rows from it)
DRUGAGE_BUILD_COMMAND = "bash scripts/run_etl.sh"
DRUGAGE_BLOCK = "atlas_drugage_slice"
#: the request budget share the step plans against (the executor kills the worker at the full budget)
_DEADLINE_SHARE = 0.9
_NO_ROW_CAP = 10_000_000
#: where the atlas data files are read from when a call names none (None: the repository root, pln_runner.ATLAS_STACK) and
#: which DrugAge file the candidates' rows come from (None: build/drugage_etl.metta, and without it the request fails with 503
#: `atlas_kb_missing`; the committed 41-compound sample is never a silent fallback). The tests point both at
#: tests/fixtures/atlas/; nothing else sets them.
ATLAS_DATA_DIR: Optional[Path] = None
ATLAS_DRUGAGE_SOURCE: Optional[Path] = None
#: the name tables and the risk-area table the candidate names are resolved with (None: data/atlas/compound_names.json and
#: data/atlas/risk_areas.json); the tests point them at their fixtures
ATLAS_NAMES_PATH: Optional[Path] = None
ATLAS_RISK_AREAS_PATH: Optional[Path] = None
#: the request-time safety tables (None: data/atlas/safety_vocabulary.json, or the one beside a test's data directory)
ATLAS_SAFETY_VOCABULARY_PATH: Optional[Path] = None

SEMANTICS = {
    "sign": "Neg = protective (the intervention lowers the disease), Pos = harmful",
    "score": ("protective value - harmful value, where a side's value is max(its best single route's s * c, its revised "
              "conclusion's s * c) (atlas-side-value, atlas-score in atlas_ranking.metta), on the protective side after the "
              "candidate's human nulls are revised in (see human_null); a side with no route is 0. Each side reports both: "
              "`best_route` and `revision` (before nulls), and `read_out` names the one taken"),
    "combination": ("routes of one sign with disjoint evidence units are revised with lib_pln's Truth_Revision, best (s * c) "
                    "first; a route that shares a unit (a link, or a study that two links restate: EvidenceId) with one "
                    "already taken is left out (`combined: false`). The max with the best "
                    "route means revising in a weaker route never takes a side below its strongest route; it can still lower "
                    "a side that two or more routes had revised above its best route"),
    "human_null": ("a HumanNull <compound> <disease or subtype> \"<pmid>\" <tier> (a human outcome study that found no "
                   "effect) is a protective-side truth value (stv 0.0 (evidence-confidence <tier>)) with its PMID as its own "
                   "evidence unit; each protective conclusion (best route, revision) is revised with every null it is "
                   "stamp-disjoint from by lib_pln's Truth_Revision (atlas-revise-nulls in atlas_ranking.metta), and the "
                   "protective value is the larger s * c of the two results (atlas-side-value). A null sharing a study with "
                   "the conclusion (a direct route on the same trial) is not revised in; a protective surrogate route (through a "
                   "Biomarker_ node) resting on the null's study is dropped (`dropped_routes`, with the reason), the direct "
                   "outcome result superseding the surrogate inference; nulls never touch the harmful side. `supportive_value` / "
                   "`supportive_read_out` are the side before the nulls, `null_revision` the two results, the item's "
                   "`human_nulls` the null evidence"),
    "relevance": ("a route counts when it ends at the disease or a subtype and passes through a relevant mechanism "
                  "(PCMechanism of the requested PC groups in the requested window and UnspecifiedWindow) or a relevant "
                  "biomarker (BiomarkerRelevance <biomarker> <condition>, the condition a PCAssociatedDisease or "
                  "PCMechanism of those rows), or is a direct compound -> disease link"),
    "animal_lifespan": ("DrugAge rows folded per paper (the candidate -> AnimalLifespan link), then the animal -> human "
                        "translation hop AnimalLifespan -> Lifespan (strength 1.0, confidence (evidence-confidence "
                        "AnimalStudies_Replicated) when any of the candidate's rows is in a vertebrate, else "
                        "(evidence-confidence AnimalStudies_Single); atlas-translation in atlas_ranking.metta), then "
                        "Lifespan -> Mortality; in the score only when the disease is a cause of death (PCCauseOfDeath) in a "
                        "requested PC row, else reported only"),
    "section": ("treatment when (Approved <candidate> <the disease or a subtype>) holds, else investigational; section_rank "
                "is the rank within the section, rank the global one"),
    "evidence_kinds": ("descriptive, not used by the score: approved; human_trial / human_trial_harm (a direct link at a "
                       "human-trial tier, not a label), human_null (a HumanNull on the disease or a "
                       "subtype), human_cohort / human_cohort_harm (a direct link at an observational "
                       "tier), drugage / drugage_harm (the animal lifespan conclusion), mechanistic / mechanistic_harm (a "
                       "counted route through a relevant mechanism), biomarker / biomarker_harm (a counted route through a "
                       "relevant biomarker); the _harm kinds are Pos (harmful) evidence"),
    "pc_contributions": "accepted and not used: the contract's read-out rule has no weight per PC group",
}


#: what `one_paper_one_unit` changes (written into `semantics` only for a request that sets it)
ONE_PAPER_SEMANTICS = (
    "with `one_paper_one_unit` a PubMed paper is one study however its id was written: a DrugAge row names it "
    "`PMID_<number>` and an Atlas link `PMID:<number>` (an EvidenceId, or a citation in the link's EffectSource "
    "reference), and without the switch the two spellings are two studies. With it, a candidate's pooled animal-lifespan "
    "link and every other link that rests on one of its papers are one evidence unit, so a route through the one is not "
    "revised together with a route through the other (the read-out's rule for a shared study, unchanged). The unit is "
    "the whole pooled link: the animal route is left out even when only one of its papers is shared. "
    "`engine.one_paper_one_unit.papers` lists each such paper with the links joined. Off by default: whether a mouse "
    "experiment and a human cohort reported in one paper are one observation or two is decision 2 of "
    "docs/atlas_pln/ACTION_POINTS.md")


def semantics(chain_confidence: str) -> dict:
    """SEMANTICS plus the strength/confidence sentence of the confidence mode this run used (engine.chain_confidence)."""
    hop = ("times 0.9 per extra hop (PLN_CHAIN_CONFIDENCE=legacy)" if chain_confidence == "legacy" else
           f"with no per-hop discount (PLN_CHAIN_CONFIDENCE={chain_confidence})")
    return {**SEMANTICS, "strength_confidence": ("the pln chainer's: strength = product of the link strengths, confidence = "
                                                 f"the library's c1*c2*... {hop}")}


class AtlasError(Exception):
    """A request the ranker answers with an HTTP failure: `status`, a machine-readable `code`, a message for the caller."""

    def __init__(self, status: int, code: str, message: str, **extra: Any) -> None:
        super().__init__(message)
        self.status, self.code, self.message, self.extra = status, code, message, extra

    def as_dict(self) -> dict:
        return {"status": self.status, "code": self.code, "message": self.message, **self.extra}


@dataclass(frozen=True)
class AtlasRequest:
    """What ALIS sends for one risk (the contract's input), plus the ranker's own switches."""
    disease: str
    sex: str
    pc_groups: tuple[str, ...]
    risk_window: Optional[str] = None
    #: restrict the pool to these names (the comparison harness), or, with `audit`, the names another system proposes;
    #: free text: each is normalised to a KB symbol (core/atlas_names.py). None = the whole pool
    candidates: Optional[tuple[str, ...]] = None
    #: audit mode (core/atlas_audit.py): every candidate gets a verdict, scored from the curated evidence when the risk
    #: area's pool holds it, from evidence built at request time when the knowledge base has no record of it, and
    #: `no_evidence_in_kb` with the reason otherwise. Needs `candidates`
    audit: bool = False
    #: 0 none, 1 the route, 2 + rule applications, 3 + evidence (core/pln_trace.py levels), per item
    trace_level: int = 0
    #: fail the request when any candidate's derivation is incomplete or refused (the default); False = report it
    require_complete: bool = True
    #: the patient block (core/atlas_safety.py, docs/atlas_pln/CONTRACT.md "Patient safety"): None = no patient, and the
    #: request is exactly what it was before the safety layer existed
    patient: Optional[dict] = dataclasses.field(default=None, compare=False)
    #: the truth-value policy (core/tv_policy.py, docs/atlas_pln/CONTRACT.md "Truth-value policies"). `legacy` = the
    #: default, and the request is exactly what it was before the switch existed; any other one of
    #: `tv_policy.REQUEST_POLICIES` values the same recorded routes again under that policy and reports the result beside
    #: the default one (core/atlas_tv.py)
    tv_policy: str = "legacy"
    #: the policy's `k` (the count that gives confidence 0.5) where it is a parameter (beta_variance: default 800)
    tv_k: Optional[float] = None
    drugage_species: Optional[str] = None
    #: value a link whose evidence is a two-arm trial from that trial's counts instead of the note's ratio and its
    #: evidence tier (data/atlas/two_sided_rules.json; core/atlas_tv.py TWO_SIDED_SEMANTICS). Needs a non-default
    #: `tv_policy`, because the result is reported inside that block
    tv_two_sided: bool = False
    #: count a PubMed paper as one study however its id was written (item G13: `PMID:27841876` on an Atlas link,
    #: `PMID_27841876` on a DrugAge row), so a candidate's animal-lifespan link and a link that cites one of its papers are
    #: one evidence unit (`ONE_PAPER_SEMANTICS`). False = the default, and the request is exactly what it was before the
    #: switch existed. It stays off until decision 2 of docs/atlas_pln/ACTION_POINTS.md (what counts as one observation)
    one_paper_one_unit: bool = False

    @classmethod
    def from_dict(cls, data: dict) -> "AtlasRequest":
        cands = data.get("candidates")
        return cls(disease=str(data.get("disease") or ""), sex=str(data.get("sex") or ""),
                   pc_groups=tuple(data.get("pc_groups") or ()), risk_window=data.get("risk_window"),
                   candidates=None if cands is None else tuple(cands), trace_level=int(data.get("trace_level") or 0),
                   require_complete=bool(data.get("require_complete", True)), audit=bool(data.get("audit", False)),
                   patient=data.get("patient"), tv_policy=str(data.get("tv_policy") or "legacy"),
                   tv_k=data.get("tv_k"), drugage_species=data.get("drugage_species"),
                   tv_two_sided=bool(data.get("tv_two_sided", False)),
                   one_paper_one_unit=bool(data.get("one_paper_one_unit", False)))

    def validate(self) -> None:
        """Refuse a malformed request (422) before anything runs. No request string ever reaches MeTTa text unless it
        matched one of these patterns."""
        if self.drugage_species is not None and (
                not isinstance(self.drugage_species, str) or not SYMBOL_RE.fullmatch(self.drugage_species)):
            raise AtlasError(422, "invalid_drugage_species", "Use a single DrugAge species symbol")
        if self.sex not in ("M", "F"):
            raise AtlasError(422, "invalid_sex", f"sex must be 'M' or 'F'; got {self.sex!r}")
        if not self.pc_groups:
            raise AtlasError(422, "invalid_pc_groups", "pc_groups is empty; send at least one PC group (e.g. 'PC1M')")
        for g in self.pc_groups:
            m = PC_GROUP_RE.match(str(g))
            if not m:
                raise AtlasError(422, "invalid_pc_groups", f"{g!r} is not a PC group of the form PC<n><M|F> (e.g. 'PC1M')")
            if m.group(2) != self.sex:
                raise AtlasError(422, "invalid_pc_groups", f"{g} is a PC group of the other sex (sex is {self.sex})")
        if self.risk_window not in WINDOWS:
            raise AtlasError(422, "invalid_risk_window", f"risk_window must be 'early', 'late' or null; got {self.risk_window!r}")
        if not self.disease.strip() or len(self.disease) > 300:
            raise AtlasError(422, "invalid_disease", "disease must be a KB symbol or a disease label of at most 300 characters")
        if self.audit and self.candidates is None:
            raise AtlasError(422, "invalid_candidates", "audit mode scores the candidates you send: `candidates` is required")
        if self.candidates is not None and len(self.candidates) > (MAX_AUDIT_CANDIDATES if self.audit else MAX_CANDIDATES):
            raise AtlasError(422, "invalid_candidates",
                             f"at most {MAX_AUDIT_CANDIDATES if self.audit else MAX_CANDIDATES} candidates per request"
                             + (" in audit mode" if self.audit else ""))
        for c in self.candidates or ():
            # free text: it is normalised to a KB symbol by tables (core/atlas_names.py) and only the symbol goes on
            if not isinstance(c, str) or not c.strip() or len(c) > MAX_CANDIDATE_CHARS or not c.isprintable():
                raise AtlasError(422, "invalid_candidates",
                                 f"{c!r} is not a candidate name (a non-empty printable string of at most "
                                 f"{MAX_CANDIDATE_CHARS} characters)")
        if not 0 <= self.trace_level <= 3:
            raise AtlasError(422, "invalid_trace_level", "trace_level is 0, 1, 2 or 3")
        if self.patient is not None and not isinstance(self.patient, dict):
            raise AtlasError(422, "invalid_patient", "patient must be an object (the patient schema of /metta/run and My "
                                                     "Patient, with the safety fields; see API.md)")
        from core import tv_policy as tvp
        if self.tv_policy not in tvp.REQUEST_POLICIES + tvp.ENGINE_POLICIES:
            raise AtlasError(422, "invalid_tv_policy", f"tv_policy is one of {', '.join(tvp.REQUEST_POLICIES)}, or "
                                                       f"{', '.join(tvp.ENGINE_POLICIES)} where its engine is installed; "
                                                       f"got {self.tv_policy!r}")
        if self.tv_k is not None and (isinstance(self.tv_k, bool) or not isinstance(self.tv_k, (int, float))):
            raise AtlasError(422, "invalid_tv_k", f"tv_k must be a positive number; got {self.tv_k!r}")
        try:
            tvp.get_policy(self.tv_policy, k=self.tv_k)
        except tvp.TvPolicyUnavailable as exc:
            # an engine policy (`pettachainer`) on a server without that engine: refused, never answered by a port
            raise AtlasError(503, "tv_policy_unavailable", str(exc)) from None
        except tvp.TvPolicyError as exc:
            raise AtlasError(422, "invalid_tv_k", str(exc)) from None
        if self.tv_two_sided and self.tv_policy == "legacy":
            raise AtlasError(422, "invalid_tv_two_sided",
                             "tv_two_sided values the links of the `tv_policy` block from their trials' counts, so it "
                             "needs a non-default tv_policy; the default response is always the engine's own numbers")


def default_settings(trace: bool = False) -> pc.ChainSettings:
    """The chainer settings of a request: the configured queue schedule and confidence mode, always the restricted rule set
    and the affine mapping (the research lanes are never reachable from a request)."""
    return dataclasses.replace(pc.settings_from_config(), ruleset="restricted", mapping="affine", trace=trace, demand=False)


# ── knowledge base assembly ─────────────────────────────────────────────────────

_CANDIDATE_RE = re.compile(r"^[ \t]*\(CandidateFor\s+[^\s()]+\s+([^\s()]+)\s*\)", re.M)


def read_stack(kb_files: Sequence[Path]) -> list[tuple[str, str]]:
    """The stack's files as (name, text) in load order. Raises AtlasError(503) naming a missing file."""
    missing = [p.name for p in kb_files if not Path(p).is_file()]
    if missing:
        raise AtlasError(503, "atlas_kb_missing", f"the atlas stack is not complete on this server: missing {', '.join(missing)}",
                         missing=missing)
    return [(Path(p).name, Path(p).read_text(encoding="utf-8")) for p in kb_files]


def assemble_kb(kb_files: Sequence[Path], drugage_source: Optional[Path] = None,
                extra_blocks: Sequence[tuple[str, str]] = ()) -> tuple[list[tuple[str, str]], dict]:
    """(blocks, info): the stack's files as (name, text) in load order, `extra_blocks` (the audit evidence of one request,
    core/atlas_audit.py) after them, then the DrugAge rows of every compound of any pool
    (ontology.drugage_selector, every row, no cap: the paper-level fold needs them all). Raises AtlasError(503) naming a
    missing file.

    `drugage_source` None means build/drugage_etl.metta; when it is missing the answer is 503 `atlas_kb_missing` naming the
    build command (the committed sample is used only when a caller passes it). `info` always says which DrugAge file was read
    and how many of its rows the slice holds: `drugage_source` (file name), `drugage_path` (as given) and `drugage_rows`
    (engine.* in the response; the comparison harness reads them to use the same rows)."""
    blocks = read_stack(kb_files) + [(str(n), str(x)) for n, x in extra_blocks]
    compounds = sorted({m.group(1) for _, text in blocks for m in _CANDIDATE_RE.finditer(text)})
    info: dict = {"drugage_source": None, "drugage_path": None, "drugage_rows": 0}
    if compounds:
        from ontology.drugage_selector import BUILD_DRUGAGE, build_drugage_slice
        source = Path(drugage_source) if drugage_source is not None else BUILD_DRUGAGE
        if not source.is_file():
            hint = (f"; generate it with `{DRUGAGE_BUILD_COMMAND}` (writes build/drugage_etl.metta from data/drugage/dataset.zip)"
                    if drugage_source is None else "")
            raise AtlasError(503, "atlas_kb_missing", f"the DrugAge rows of the candidates are not on this server: {source} is "
                             f"missing{hint}", missing=[source.name], build_command=DRUGAGE_BUILD_COMMAND)
        text, rows = build_drugage_slice(compounds, best_per_compound=False, limit=_NO_ROW_CAP, source=source)
        info = {"drugage_source": source.name, "drugage_path": _shown_path(source), "drugage_rows": len(rows)}
        if rows:
            blocks.append((DRUGAGE_BLOCK, text))
    return blocks, info


def assemble_application(files: Sequence[Path], drugage_source: Optional[Path] = None,
                         extra: Sequence[tuple[str, str]] = ()) -> tuple[list[tuple[str, str]], dict]:
    """Use every application fact once, including the complete generated DrugAge table."""
    from ontology.drugage_selector import BUILD_DRUGAGE
    source = Path(drugage_source or BUILD_DRUGAGE)
    if not source.is_file():
        raise AtlasError(503, "atlas_kb_missing", f"Missing {source.name}. Run {DRUGAGE_BUILD_COMMAND}",
                         missing=[source.name], build_command=DRUGAGE_BUILD_COMMAND)
    paths = [p for p in files if p.resolve() != BUILD_DRUGAGE.resolve()]
    blocks = read_stack(list(dict.fromkeys([*paths, source]))) + list(extra)
    rows = sum(t.count("(UsesIntervention DrugAgeRow_") for n, t in blocks if n == source.name)
    return blocks, dict(drugage_source=source.name, drugage_path=_shown_path(source), drugage_rows=rows)


def _shown_path(path: Path) -> str:
    """The path relative to the repository when it lies in it (no server paths in a response), else as given."""
    from core.pln_runner import ONTOLOGY_DIR
    try:
        return str(Path(path).absolute().relative_to(Path(ONTOLOGY_DIR).absolute()))
    except ValueError:
        return str(path)


#: provenance facts that only Python reads, from the block text (`effect_sources`, the audit plan, the comparison
#: harness): no query of the engine matches them, so they are not loaded into it. PeTTa's peak memory at load grows with
#: the text it parses (measured: about 0.25 KB per character), and these lines are most of the atlas data files' text.
PROVENANCE_HEADS = ("(EffectSource ", "(ApprovedSource ", "(CandidateReason ", "(CandidateExcluded ", "(MechanismNotLinked ",
                    "(CandidateUnlinked ", "(GeneInPathwaySource ")


def engine_text(blocks: Sequence[tuple[str, str]]) -> str:
    """The text the PeTTa child loads: the blocks in order, each provenance-only line (`PROVENANCE_HEADS`) left empty. The
    line count of every block is unchanged; `kb_version` and every file:line the answer reports are of the full blocks."""
    out: list[str] = []
    for _, text in blocks:
        if not any(h in text for h in PROVENANCE_HEADS):
            out.append(text)
            continue
        out.append("\n".join("" if line.startswith(PROVENANCE_HEADS) else line for line in text.split("\n")))
    # Keep all source records in blocks, but assert each claim only once.
    from core.knowledge_base import unique_fact_blocks
    return "\n".join(unique_fact_blocks(out))


LIBRARY_BLOCK = "lib_pln_restricted.metta"


def load_order(blocks: Sequence[tuple[str, str]]) -> list[tuple[str, str]]:
    """The blocks in the order the child loads them: the stack's files and the DrugAge slice, then the vendored library
    (restricted rule set), then atlas_ranking.metta. PeTTa compiles a call to a function it does not know yet as data, so the
    read-out file has to come after Truth_Revision and StampDisjoint are defined; the library is loaded once, here."""
    from core.pln_runner import ATLAS_RANKING_FILE
    rest = [b for b in blocks if b[0] != ATLAS_RANKING_FILE]
    ranking = [b for b in blocks if b[0] == ATLAS_RANKING_FILE]
    return rest + [(LIBRARY_BLOCK, pc.library_text("restricted"))] + ranking


def kb_version(blocks: Sequence[tuple[str, str]]) -> str:
    """sha256 of the text the ranker loads, in load order (`load_order`: the stack's files, the DrugAge slice when there is
    one, the vendored library, atlas_ranking.metta), newline-joined: everything the answer depends on."""
    return hashlib.sha256("\n".join(text for _, text in blocks).encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class EffectSourceRow:
    kind: str
    reference: str
    category: str


def _attach_support(links: list[pc.Link], blocks: Sequence[tuple[str, str]],
                    sources: dict[str, EffectSourceRow]) -> None:
    """Restore independent support for a single deduplicated Effect.

    The generated files retain one row per citation for hold-out by study.
    One engine claim can have several evidence stamps. Identical citations
    count once. The ranker's EvidenceId rules still group shared studies.
    """
    claims = {}
    for name, text in blocks:
        if "(EffectSource " not in text:
            continue
        for number, line in enumerate(text.splitlines(), 1):
            location = f"{name}:{number}"
            if location in sources:
                claim = pc.parse_sexpr(line.split(";")[0].strip())
                claims.setdefault(claim, {}).setdefault(sources[location].reference, location)
    by_location = {next(iter(group.values())): list(group.values())[1:]
                   for group in claims.values() if len(group) > 1}
    if by_location:
        links.extend([dataclasses.replace(link, source=location)
                      for link in links for location in by_location.get(link.source, ())])
        pc.assign_ids(links)
        pc.assert_ids_unique_along_paths(links)


def effect_sources(blocks: Sequence[tuple[str, str]]) -> tuple[dict[str, EffectSourceRow], list[str]]:
    """{"file:line" of an Effect atom: its EffectSource sibling} and the problems found. The contract puts the sibling on the
    line after its Effect; one naming other endpoints is a problem, not a source."""
    out: dict[str, EffectSourceRow] = {}
    problems: list[str] = []
    for name, text in blocks:
        if "(EffectSource" not in text:
            continue
        lines = text.split("\n")
        for i, line in enumerate(lines):
            if not line.lstrip().startswith("(Effect "):
                continue
            j = i + 1
            while j < len(lines) and (not lines[j].strip() or lines[j].lstrip().startswith(";")):
                j += 1
            if j >= len(lines) or not lines[j].lstrip().startswith("(EffectSource"):
                continue
            try:
                eff = pc.parse_sexpr(line.split(";")[0].strip())
                src = pc.parse_sexpr(lines[j].strip())
            except pc.PlnChainerError:
                problems.append(f"{name}:{j + 1}: an EffectSource that does not parse")
                continue
            if not (isinstance(src, tuple) and len(src) == 6 and isinstance(eff, tuple) and len(eff) >= 3):
                problems.append(f"{name}:{j + 1}: an EffectSource that is not (EffectSource from to Kind \"ref\" Category)")
                continue
            if (pc.serialize(src[1]), pc.serialize(src[2])) != (pc.serialize(eff[1]), pc.serialize(eff[2])):
                problems.append(f"{name}:{j + 1}: EffectSource names {pc.serialize(src[1])} -> {pc.serialize(src[2])}, its Effect "
                                f"{pc.serialize(eff[1])} -> {pc.serialize(eff[2])}")
                continue
            ref = str(src[4])
            if len(ref) >= 2 and ref[0] == ref[-1] == '"':
                ref = ref[1:-1]
            out[f"{name}:{i + 1}"] = EffectSourceRow(str(src[3]), ref, str(src[5]))
    return out, problems


# ── the per-candidate pre-filter ────────────────────────────────────────────────

def _forward(out_by: dict, starts: Iterable[str]) -> set:
    seen = set(starts)
    frontier = list(seen)
    while frontier:
        node = frontier.pop()
        for link in out_by.get(node, ()):
            if not link.terminal and link.dst not in seen:
                seen.add(link.dst)
                frontier.append(link.dst)
    return seen


def _backward(in_by: dict, ends: Iterable[str]) -> set:
    seen = set(ends)
    frontier = list(seen)
    while frontier:
        node = frontier.pop()
        for link in in_by.get(node, ()):
            if link.src not in seen:
                seen.add(link.src)
                frontier.append(link.src)
    return seen


def _in_edges(links: Sequence[pc.Link]) -> dict:
    in_by: dict[str, list] = {}
    for link in links:
        in_by.setdefault(link.dst, []).append(link)
    return in_by


def prune_links(links: Sequence[pc.Link], candidate: str, relevant: Iterable[str], targets: Iterable[str], *,
                out_by: Optional[dict] = None, in_by: Optional[dict] = None) -> list[pc.Link]:
    """The links that can lie on a route of `candidate` the read-out rule counts, in input order: on a walk from the candidate
    through a relevant mechanism to a target, a direct candidate -> target link, or the candidate's DrugAge lift and
    `Lifespan -> Mortality`, through its own translation hop `AnimalLifespan -> Lifespan`. An over-approximation of the
    counted routes (the rule is applied to every derived route again);
    never an under-approximation, so no counted route is lost and the library's sub-graph stays small."""
    out_by = pc.out_edges(links) if out_by is None else out_by
    in_by = _in_edges(links) if in_by is None else in_by
    targets = set(targets)
    forward = _forward(out_by, [candidate])
    to_target = _backward(in_by, targets)
    rel = set(relevant) & forward & to_target
    to_rel = _backward(in_by, rel) if rel else set()
    from_rel = _forward(out_by, rel) if rel else set()
    animal = any(l.kind == "drugage" for l in out_by.get(candidate, ()))
    keep: list[pc.Link] = []
    for link in links:
        if link.src not in forward:
            continue
        direct = link.src == candidate and link.dst in targets and not link.terminal
        through = bool(rel) and ((link.dst in to_rel and link.src not in targets) or (link.src in from_rel and link.dst in to_target))
        lifespan = animal and ((link.src == candidate and link.kind == "drugage")
                               or (link.kind == "translation" and link.detail.get("candidate") == candidate)
                               or (link.src == LIFESPAN and link.dst == MORTALITY))
        if direct or through or lifespan:
            keep.append(link)
    return keep


def _irrelevant_reason(cand: str, disease: str, out_by: dict, in_by: dict, targets: Iterable[str], mechanisms: set,
                       pc_groups: Sequence[str], windows: Sequence[str]) -> Optional[str]:
    """Why `cand` has no counted disease route although the unpruned graph takes it to a target: the mechanisms (or
    biomarkers) its routes pass are not relevant to the request (None when no route of it reaches a target at all)."""
    forward = _forward(out_by, [cand])
    if not forward & set(targets):
        return None
    on_way = sorted(forward & _backward(in_by, targets) & mechanisms)
    what = "mechanisms or biomarkers" if any(n.startswith("Biomarker_") for n in on_way) else "mechanisms"
    return (f"its routes to {disease} pass only through {what} not relevant to {', '.join(pc_groups)} in "
            f"{' and '.join(windows)}" + (f" ({', '.join(on_way)})" if on_way else ""))


# ── the step that runs in the PeTTa child ───────────────────────────────────────

Evaluate = Callable[[str], list]


def _tv(s: float, c: float) -> dict:
    return {"strength": s, "confidence": c}


class AtlasStep:
    """`run_program(..., after_load=step)`: everything the ranking needs, in the child, after the stack is loaded."""

    def __init__(self, request: AtlasRequest, blocks: Sequence[tuple[str, str]], settings: pc.ChainSettings,
                 deadline_s: Optional[float] = None, tier_overrides: Optional[dict] = None,
                 original_tiers: Optional[dict] = None, safety: Optional[dict] = None) -> None:
        self.request = request
        #: the patient's facts and the lab-relation table (core/atlas_safety.py), None without a patient block
        self.safety = safety
        #: candidate -> its safety findings (set in _rank when there is a patient)
        self._safety: dict[str, list[dict]] = {}
        #: research only (`rank(..., tier_overrides=)`): {EvidenceCategory: confidence}; never set by the HTTP route
        self.tier_overrides = dict(tier_overrides or {})
        self.original_tiers = dict(original_tiers or {})
        self.blocks = tuple(blocks)
        self.settings = settings
        self.deadline_s = deadline_s
        self.result: Optional[dict] = None
        #: per request (set in _rank): evidence id -> its evidence unit; evidence id -> the studies it rests on; the
        #: relevant biomarkers
        self._units: dict[int, int] = {}
        self._studies: dict[int, list[str]] = {}
        self._biomarkers: set[str] = set()
        #: candidate -> its human null evidence relevant to the request (HumanNull on the disease or a subtype)
        self._nulls: dict[str, list[dict]] = {}
        #: candidate -> its dropped surrogate routes, when nothing else of it counted (named in not_scored)
        self._dropped_only: dict[str, list[dict]] = {}
        #: the request's truth-value policy when it is not the default (set in _rank, once the library's constants are read)
        self._policy: Any = None
        #: the two-arm trials behind the links, loaded only for a request that asks for them (`tv_two_sided`)
        self._two_sided: Any = None
        #: with `one_paper_one_unit`: the papers named in two spellings and the links each joined (engine.one_paper_one_unit)
        self._one_paper: list[dict] = []

    def __call__(self, engine: Any) -> dict:
        try:
            out = self._rank(engine)
        except AtlasError as exc:
            out = {"error": exc.as_dict()}
        return json.loads(json.dumps(out, default=str))

    def receive(self, stats: dict) -> None:
        self.result = stats.get("chain")

    # -- helpers
    def _translate(self, ev: Evaluate, links: list, nodes: dict, pool: list[str]) -> list:
        """The animal -> human translation hop (atlas_ranking.metta, `atlas-translation`): each pooled DrugAge link
        `<compound> -> Lifespan` becomes `<compound> -> AnimalLifespan`, and the compound gets its own link
        `AnimalLifespan -> Lifespan` with the truth value the engine gives (strength 1.0, the confidence of its tier), with an
        evidence id of its own. The per-candidate pre-filter hands each derivation only its candidate's hop."""
        # Explicit evaluation snapshots already contain just the pooled candidates.
        # Retain their original translation metadata even for a filtered request.
        candidates = set(pool)
        if any(name == DRUGAGE_BLOCK for name, _ in self.blocks):
            candidates.update(m.group(1) for _, text in self.blocks for m in _CANDIDATE_RE.finditer(text))
        drug = sorted({link.src for link in links if link.src in candidates and link.kind == "drugage" and link.dst == LIFESPAN})
        if not drug:
            return links
        from core.pln_runner import ATLAS_RANKING_FILE
        ranking = next((text for name, text in self.blocks if name == ATLAS_RANKING_FILE), "")
        line = next((i for i, text in enumerate(ranking.split("\n"), start=1)
                     if text.startswith("(= (atlas-translation $s $c)")), 0)
        next_id = max((link.id for link in links), default=0) + 1
        out = list(links)
        for link in out:
            if link.kind == "drugage" and link.dst == LIFESPAN:
                link.dst = ANIMAL_LIFESPAN
        nodes.setdefault(ANIMAL_LIFESPAN, ANIMAL_LIFESPAN)
        species = self.request.drugage_species
        if species:
            vertebrates = ev("(match &self (Inheritance $sp Vertebrate) $sp)")
            tier = "AnimalStudies_Replicated" if species in vertebrates else "AnimalStudies_Single"
        for comp in drug:
            if species:
                got = ev(f"(AtlasTranslation {tier} (stv 1.0 (evidence-confidence {tier})))")
            else:
                got = ev(f"(atlas-translation &self {comp})") if SYMBOL_RE.match(comp) else []
            tree = pc.parse_sexpr(got[0]) if len(got) == 1 else None
            if not (isinstance(tree, tuple) and len(tree) == 3 and tree[0] == "AtlasTranslation"):
                raise pc.PlnChainerError(f"atlas-translation gave no translation hop for {comp}: {got!r}"[:200])
            s, c = pc._truth(tree[2])
            if s is None or c is None or not (0.0 < c < 1.0):
                raise pc.PlnChainerError(f"atlas-translation gave a truth value that is not usable for {comp}: {got[0][:120]}")
            out.append(pc.Link(ANIMAL_LIFESPAN, LIFESPAN, "Pos", s, c, kind="translation", needs_continuation=True,
                               source=f"{ATLAS_RANKING_FILE}:{line}", tier=str(tree[1]),
                               detail={"candidate": comp, "hop": TRANSLATION_SOURCE}, id=next_id))
            next_id += 1
        pc.assert_ids_unique_along_paths(out)
        return out

    @staticmethod
    def _evidence_units(ev: Evaluate, links: list, sources: dict, warnings: list,
                        one_paper: Optional[list] = None) -> tuple[dict, dict, dict]:
        """(units, studies, links per study). `(EvidenceId <from> <to> "<study>")` says the link from -> to rests on that study
        (the same study restated by two layers carries the same id: a drug's outcome trial behind both its disease link and
        its biomarker link). When two links join from -> to, the id names the one whose EffectSource reference cites it.
        Links that rest on one study are one evidence unit: the smallest of their evidence ids; every other link is a unit
        of its own. The chainer's ids stay unique (the library refuses a chain whose premises share one); units are used
        only where independence is decided, the revision of a candidate's routes (atlas-combine). An id that names no link
        is a warning.

        `one_paper` (a list to fill; None = off, the default) is the request's `one_paper_one_unit` (item G13). A DrugAge
        row names its paper `PMID_<number>` and an Atlas link names it `PMID:<number>`, so without it a paper behind a
        candidate's pooled animal-lifespan link and behind another link is two studies. With it, the papers of each
        pooled DrugAge link (`detail["papers"]`) are read with `study_ids.pubmed_id`, and every other link that rests on
        one of them (an `EvidenceId` naming it, or its EffectSource reference citing it: the rule `_human_nulls` already
        uses for a null's study) joins that link's unit. Nothing else is joined: two Atlas links are still one unit only
        through an `EvidenceId`. Each paper joined is appended to `one_paper`."""
        rows: set[tuple[str, str, str]] = set()
        for raw in ev("(match &self (EvidenceId $a $b $i) (E $a $b $i))"):
            tree = pc.parse_sexpr(raw)
            if isinstance(tree, tuple) and len(tree) == 4 and tree[0] == "E":
                sid = str(tree[3])
                if len(sid) >= 2 and sid[0] == sid[-1] == '"':
                    sid = sid[1:-1]
                rows.add((pc.serialize(tree[1]), pc.serialize(tree[2]), sid))
        by_pair: dict[tuple[str, str], list] = {}
        for link in links:
            by_pair.setdefault((link.src, link.dst), []).append(link)
        per_study: dict[str, list] = {}
        for a, b, sid in sorted(rows):
            found = by_pair.get((a, b), [])
            if len(found) > 1:
                found = [l for l in found if (s := sources.get(l.source)) is not None and cites(s.reference, sid)]
            if not found:
                warnings.append(f'(EvidenceId {a} {b} "{sid}") names no single link of the knowledge base (none joins '
                                f'{a} -> {b}, or several do and none cites {sid}); it is ignored')
                continue
            per_study.setdefault(sid, []).extend(found)
        if one_paper is not None:
            # the PubMed papers each link rests on, by number: a pooled DrugAge link's papers, an Atlas link's EvidenceId
            # studies and the papers its reference cites
            written: dict[tuple[int, str], set[str]] = {}       # (link id, number) -> the spellings read
            by_number: dict[str, list] = {}
            named = {(link.id, sid) for sid, group in per_study.items() for link in group}
            for link in links:
                if link.kind == "drugage":
                    spelled = [str(p) for p in link.detail.get("papers", ()) if p]
                else:
                    src = sources.get(link.source)
                    spelled = [sid for lid, sid in sorted(named) if lid == link.id]
                    spelled += [as_written for _, as_written in cited_pubmed(src.reference if src is not None else "")]
                for text in spelled:
                    number = pubmed_id(text)
                    if number is None:
                        continue
                    if (link.id, number) not in written:
                        by_number.setdefault(number, []).append(link)
                    written.setdefault((link.id, number), set()).add(text)
            for number, group in sorted(by_number.items(), key=lambda kv: (len(kv[0]), kv[0])):
                animal = [l for l in group if l.kind == "drugage"]
                other = [l for l in group if l.kind != "drugage"]
                if not (animal and other):
                    continue
                key = study_key(number)
                have = per_study.setdefault(key, [])
                have.extend(l for l in animal + other if all(l is not x for x in have))
                one_paper.append({
                    "paper": key,
                    "spellings": sorted({t for l in group for t in written[(l.id, number)]}),
                    "links": [{"from": l.src, "to": l.dst, "sign": l.sign, "kind": l.kind, "evidence_id": l.id,
                               "written": sorted(written[(l.id, number)]),
                               "papers_pooled": len([p for p in l.detail.get("papers", ()) if p]) if l.kind == "drugage"
                               else None} for l in animal + other]})
        parent = {link.id: link.id for link in links}

        def find(x: int) -> int:
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for group in per_study.values():
            for link in group[1:]:
                ra, rb = find(group[0].id), find(link.id)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
        units = {link.id: find(link.id) for link in links}
        studies: dict[int, list[str]] = {}
        for sid, group in sorted(per_study.items()):
            for link in group:
                studies.setdefault(link.id, []).append(sid)
        return units, studies, per_study

    def _human_nulls(self, ev: Evaluate, pool: Sequence[str], targets: Sequence[str], links: list, sources: dict,
                     warnings: list, skipped: list) -> dict[str, list[dict]]:
        """candidate -> its human null outcome evidence for the request: `(HumanNull <candidate> <t> "<pmid>" <tier>)` for t
        the disease or a subtype (`atlas-human-null`), one entry per study. Its truth value is the engine's
        `(atlas-null-truth <tier>)` = (stv 0.0 (evidence-confidence <tier>)); a tier with no confidence is warned and the
        null left out, and one at confidence 1.0 is left out by name like a link (rule 5: Truth_Revision gives no result at
        c = 1). Its evidence units: those of the links that rest on the same study (an `EvidenceId` naming the PMID, or an
        EffectSource reference citing `PMID:<pmid>`), else a fresh unit of its own, so it is stamp-disjoint from every route
        not built on that trial."""
        next_unit = max((link.id for link in links), default=0) + 1
        truth: dict[str, Optional[tuple[float, float]]] = {}
        out: dict[str, list[dict]] = {}
        for cand in pool:
            if not SYMBOL_RE.match(cand):
                continue
            seen: dict[str, dict] = {}
            for t in targets:
                if not SYMBOL_RE.match(t):
                    continue
                for raw in ev(f"(atlas-human-null &self {cand} {t})"):
                    tree = pc.parse_sexpr(raw)
                    if not (isinstance(tree, tuple) and len(tree) == 3 and tree[0] == "AtlasNull"):
                        continue
                    pmid, tier = study_id(str(tree[1]).strip('"')), str(tree[2])
                    if pmid in seen:
                        continue
                    if tier not in truth:
                        got: list = []
                        try:                            # an untyped tier is a PeTTa type error: a warning, not a failure
                            got = ev(f"(atlas-null-truth {tier})") if SYMBOL_RE.match(tier) else []
                        except Exception:               # noqa: BLE001
                            got = []
                        s, c = pc._truth(pc.parse_sexpr(got[0])) if len(got) == 1 else (None, None)
                        truth[tier] = (s, c) if s is not None and c is not None else None
                    atom = f'(HumanNull {cand} {t} "{pmid}" {tier})'
                    if truth[tier] is None:
                        warnings.append(f"{atom}: evidence category {tier} has no evidence-confidence; the null is left out")
                        continue
                    s, c = truth[tier]
                    if not 0.0 < c < 1.0:
                        warnings.append(f"{atom} has confidence {c} by its tier; lib_pln's Truth_Revision gives no result at "
                                        f"c = 1 (rule 5), so the null is left out of this ranking")
                        skipped.append({"from": cand, "to": t, "reason": "ConfidenceOne", "kind": "human_null",
                                        "origin": "curated", "atom": atom})
                        continue
                    # a reference cites a null's study as a PubMed paper or not at all (a registry id in a reference is
                    # not read as one, as before)
                    paper = pubmed_id(pmid) is not None
                    same = [link for link in links
                            if any(study_id(sid) == pmid for sid in self._studies.get(link.id, ()))
                            or (paper and (src := sources.get(link.source)) is not None and cites(src.reference, pmid))]
                    units = sorted({self._units.get(link.id, link.id) for link in same})
                    if not units:
                        units = [next_unit]
                        next_unit += 1
                    seen[pmid] = {"pmid": pmid, "disease": t, "tier": tier, "strength": s, "confidence": c, "atom": atom,
                                  "units": units, "same_study": [f"{link.src} -> {link.dst}" for link in same]}
            if seen:
                out[cand] = sorted(seen.values(), key=lambda n: (-n["confidence"], n["pmid"]))
        return out

    def _with_nulls(self, entry: dict, cand: str) -> dict:
        """A not-scored entry of a candidate that has human null evidence on the disease: the nulls are named (a null and
        an absence are different answers), though with no supporting route there is nothing for them to revise."""
        nulls = self._nulls.get(cand) or []
        if nulls:
            entry["human_nulls"] = [{k: n[k] for k in ("pmid", "disease", "tier")} for n in nulls]
            entry["reason"] += ("; its human outcome evidence here is a no-effect finding ("
                                + ", ".join(f"PMID {n['pmid']}" for n in nulls) + "), and nothing supports it")
        return entry

    @staticmethod
    def _symbols(ev: Evaluate, expr: str) -> list[str]:
        seen: list[str] = []
        for x in ev(expr):
            if x not in seen:
                seen.append(x)
        return seen

    def _rank(self, engine: Any) -> dict:
        req = self.request
        st = self.settings
        ev: Evaluate = lambda expr: [str(x) for x in engine.run("!" + expr)]
        t0 = time.perf_counter()
        started = time.monotonic()
        budget = float(self.deadline_s) if self.deadline_s else pc.request_budget_s()
        windows = WINDOWS[req.risk_window]

        # the disease: a KB symbol, or a label the read-out file maps to one
        known: set[str] = set()
        for expr in ("(match &self (CandidateFor $d $c) $d)", "(match &self (PCAssociatedDisease $p $w $d) $d)",
                     "(match &self (DiseaseLabel $d $l) $d)"):
            known.update(ev(expr))
        labels: dict[str, str] = {}
        # ALIS's label (DiseaseLabel, atlas_ranking.metta) first, then the table's own text (DiseaseText, atlas_linage2_pc.metta)
        for head in ("DiseaseLabel", "DiseaseText"):
            for raw in ev(f"(match &self ({head} $d $l) (L $d $l))"):
                tree = pc.parse_sexpr(raw)
                if isinstance(tree, tuple) and len(tree) == 3 and (head == "DiseaseLabel" or str(tree[1]) in known):
                    label = str(tree[2]).strip('"')
                    labels.setdefault(norm_label(label), str(tree[1]))
        asked = req.disease.strip()
        disease = asked if (SYMBOL_RE.match(asked) and asked in known) else labels.get(norm_label(asked))
        if disease is None or not SYMBOL_RE.match(disease):
            raise AtlasError(422, "unknown_disease", f"{asked!r} is neither a disease symbol of the atlas nor a label of one",
                             known_diseases=sorted(known), known_labels=sorted(labels))

        # the PC rows and the relevant mechanisms
        rows: set[tuple[str, str]] = set()
        for raw in ev("(match &self (PCGroupWindow $p $w) (R $p $w))"):
            tree = pc.parse_sexpr(raw)
            if isinstance(tree, tuple) and len(tree) == 3:
                rows.add((str(tree[1]), str(tree[2])))
        missing = [g for g in req.pc_groups if not any((g, w) in rows for w in windows)]
        if missing:
            raise AtlasError(422, "unknown_pc_group", f"no LinAge2 row for {', '.join(missing)} in {' or '.join(windows)}",
                             unknown=missing)
        relevant: list[str] = []
        for g in req.pc_groups:
            for w in windows:
                for m in ev(f"(atlas-relevant-mechanism &self {g} {w})"):
                    if m not in relevant:
                        relevant.append(m)
        relevant_biomarkers: list[str] = []
        for g in req.pc_groups:
            for w in windows:
                for b in ev(f"(atlas-relevant-biomarker &self {g} {w})"):
                    if b not in relevant_biomarkers:
                        relevant_biomarkers.append(b)
        relevant_nodes = relevant + [b for b in relevant_biomarkers if b not in relevant]
        targets = self._symbols(ev, f"(atlas-disease-target &self {disease})")
        if disease not in targets:
            targets.insert(0, disease)
        mortality_in_score = any(ev(f"(atlas-cause-of-death &self {g} {w} {t})")
                                 for g in req.pc_groups for w in windows for t in targets)
        relevance = self._relevance(ev, req.pc_groups, windows, targets)
        lifestyle: list[str] = []
        screening: list[str] = []
        preventive_care: list[str] = []
        for g in req.pc_groups:
            for w in windows:
                for head, into in (("PCRecommends", lifestyle), ("PCScreening", screening),
                                   ("PCPreventiveCare", preventive_care)):
                    for item in ev(f"(match &self ({head} {g} {w} $l) $l)"):
                        if item not in into:
                            into.append(item)
        pool: list[str] = []
        for t in targets:
            for c in ev(f"(atlas-candidate &self {t})"):
                if c not in pool:
                    pool.append(c)
        if not pool and not req.audit:
            # a disease the PC layer names but no pool covers: an empty "complete" ranking would read as "nothing helps"
            pooled = sorted(set(ev("(match &self (CandidateFor $d $c) $d)")))
            raise AtlasError(422, "no_candidate_pool",
                             f"{disease} has no candidate pool in the atlas (no CandidateFor of it or of a subtype), so there is "
                             f"nothing to rank; the diseases with a pool are: {', '.join(pooled) or 'none'}",
                             disease_symbol=disease, disease_targets=targets, diseases_with_pool=pooled)
        not_scored: list[dict] = []
        if req.candidates is not None:
            # symbols by now: rank_atlas resolved the caller's names (core/atlas_names.py) and passes only KB symbols on
            wanted = [c for c in dict.fromkeys(req.candidates) if SYMBOL_RE.match(str(c))]
            for c in wanted:
                if c not in pool:
                    not_scored.append({"name": c, "reason": f"not in the candidate pool of {disease}"})
            pool = [c for c in pool if c in set(wanted)]
        approved: set[str] = set()
        for raw in ev("(match &self (Approved $c $d) (A $c $d))"):
            tree = pc.parse_sexpr(raw)
            if isinstance(tree, tuple) and len(tree) == 3 and str(tree[2]) in targets:
                approved.add(str(tree[1]))
        all_mechanisms = set(ev("(match &self (PCMechanism $p $w $m) $m)"))
        # the nodes whose relevance a request decides: an irrelevant one is named when it is why nothing counts
        all_mechanisms |= set(ev("(match &self (BiomarkerRelevance $b $c) $b)"))

        # the links, read off the space with the knowledge base's own functions (the chainer's reader)
        sources, problems = effect_sources(self.blocks)
        folder = None
        signed = {}
        if req.drugage_species:
            from functools import partial
            from ontology.drugage_species import signed_fold
            if req.drugage_species not in ev("(match &self (, (UsesIntervention $row $compound) (UsesSpecies $row $sp)) $sp)"):
                raise AtlasError(422, "invalid_drugage_species", "Species is absent from the loaded DrugAge rows")
            halfsat = pc.number(pc._one(ev, "(lifespan-halfsat)"))
            if halfsat is None or halfsat <= 0:
                raise pc.PlnChainerError("Signed DrugAge pooling needs a positive lifespan-halfsat")
            folder = partial(signed_fold, species=req.drugage_species, halfsat=halfsat, report=signed)
        links, skipped, nodes = pc.collect_links(ev, self.blocks, caller_blocks=(), fold=folder, drugage_fold=st.drugage_fold,
                                                 zero_rows=st.drugage_zero_rows)
        _attach_support(links, self.blocks, sources)
        warnings = list(problems)
        # contract rule 5: no confidence of exactly 1.0 (lib_pln's Truth_Revision gives no result at c = 1). Such a link is left
        # out, named, and the rest is ranked; only the definitional Lifespan -> Mortality bridge may carry it.
        kept: list[pc.Link] = []
        for link in links:
            if link.confidence >= 1.0 and (link.src, link.dst) not in DEFINITIONAL_BRIDGES:
                atom = f"(Effect {link.src} {link.dst} {link.sign} (stv {pc.fnum(link.strength)} {pc.fnum(link.confidence)}))"
                where = link.source or link.kind
                warnings.append(f"{where}: {atom} has confidence 1.0, which the contract forbids (lib_pln's Truth_Revision "
                                f"gives no result at c = 1); the link is left out of this ranking")
                skipped.append({"from": link.src, "to": link.dst, "reason": "ConfidenceOne", "kind": link.kind,
                                "origin": "curated", "atom": f"{where} {atom}"})
                continue
            kept.append(link)
        links = kept
        links = self._translate(ev, links, nodes, pool)
        if self.tier_overrides:
            # a link whose EffectSource names an overridden tier gets the override in place of that tier, scaled the same way
            # when its confidence is a documented calibration of the tier (c = k x tier); the tier table itself was rewritten
            # in the text before the load (`apply_tier_overrides`), which covers the DrugAge lift, the translation hop and every
            # stored call. A link written with a stored call `(evidence-confidence <Tier>)` (link.tier set) already holds the
            # new number after the load: scaling it again would give new^2 / old.
            for link in links:
                src = sources.get(link.source)
                if src is None or src.category not in self.tier_overrides or link.tier:
                    continue
                old = self.original_tiers.get(src.category)
                new = self.tier_overrides[src.category]
                link.confidence = new if not old else min(new * link.confidence / old, 0.999999)
        tiers: dict[str, Optional[float]] = {}
        for link in links:
            src = sources.get(link.source)
            if src is None:
                continue
            if src.category not in tiers:
                try:                                    # an untyped category is a PeTTa type error: a warning, not a failure
                    out = ev(f"(evidence-confidence {src.category})") if SYMBOL_RE.match(src.category) else []
                except Exception:                       # noqa: BLE001
                    out = []
                tiers[src.category] = pc.number(out[0]) if len(out) == 1 else None
            tier = tiers[src.category]
            if tier is None:
                warnings.append(f"{link.source}: evidence category {src.category} has no evidence-confidence")
            elif abs(tier - link.confidence) > 1e-9:
                warnings.append(f"{link.source}: confidence {link.confidence} is not (evidence-confidence {src.category}) = {tier}")
        self._one_paper = []
        self._units, self._studies, shared = self._evidence_units(
            ev, links, sources, warnings, self._one_paper if req.one_paper_one_unit else None)
        self._nulls = self._human_nulls(ev, pool, targets, links, sources, warnings, skipped)
        safety_table: dict = {}
        if self.safety is not None:
            safety_table = self._safety_findings(ev, pool, links)
        t1 = time.perf_counter()

        # plan every candidate's derivation before the library is loaded
        out_by = pc.out_edges(links)
        in_by = _in_edges(links)
        status: dict[str, dict] = {}
        plans: dict[str, tuple[list, list]] = {}
        modelled = 0.0
        for cand in pool:
            if cand not in out_by:
                not_scored.append(self._with_nulls(
                    {"name": cand, "reason": "no Effect link and no DrugAge row for it in the knowledge base"}, cand))
                status[cand] = {"status": "no_route", "links": 0}
                continue
            sub = prune_links(links, cand, relevant_nodes, targets, out_by=out_by, in_by=in_by)
            if not sub:
                reason = (_irrelevant_reason(cand, disease, out_by, in_by, targets, all_mechanisms, req.pc_groups, windows)
                          or f"no route from it reaches {disease} or a subtype")
                not_scored.append(self._with_nulls({"name": cand, "reason": reason}, cand))
                status[cand] = {"status": "no_route", "links": 0}
                continue
            try:
                plan = pc.plan_sources(sub, st, [cand], budget_s=budget)
            except pc.PlnInputError as exc:
                not_scored.append({"name": cand, "reason": f"derivation refused by the planner: {exc}"})
                status[cand] = {"status": "refused", "links": len(sub), "message": str(exc)}
                continue
            modelled += sum(p.seconds for p in plan)
            plans[cand] = (sub, plan)
            status[cand] = {"status": "planned", "links": len(sub),
                            "walks": plan[0].stats.states if plan else 0, "modelled_s": round(sum(p.seconds for p in plan), 4)}
        refusing = not (st.control or st.on_incomplete != "retry")
        if refusing and budget > 0 and modelled > 0.8 * budget:
            raise AtlasError(422, "atlas_refused",
                             f"the derivations would take about {modelled:,.1f} s for {len(plans)} candidate(s) (modelled), "
                             f"more than the {budget:g} s the request has; send fewer candidates", modelled_s=modelled)
        t2 = time.perf_counter()

        # the library is part of the loaded text, before atlas_ranking.metta (PeTTa compiles a call to a function it does not
        # know yet as data, so the read-out file must be loaded after Truth_Revision and StampDisjoint exist)
        leak = discount = 0.0
        tables: dict[str, Any] = {}
        if plans:
            leak = pc.probe_library(ev)
            discount = pc.read_discount(ev)
        if req.tv_policy != "legacy":
            # the same recorded routes are valued again under this policy, in Python, after the default read-out
            from core import atlas_tv
            self._policy = atlas_tv.request_policy(req.tv_policy, req.tv_k, leak=leak, hop_discount=discount)
            if req.tv_two_sided:
                # a request that asks for the counts and cannot have them fails, rather than quietly using the tiers
                try:
                    self._two_sided = atlas_tv.load_two_sided()
                except atlas_tv.RevalueError as exc:
                    raise AtlasError(503, "two_sided_rules_missing", str(exc)) from None
        t3 = time.perf_counter()
        deadline_at = started + 0.85 * budget if budget > 0 else None
        for cand, (sub, plan) in plans.items():
            try:
                table = pc.compute_table(ev, sub, leak=leak, discount=discount, settings=st, sources=[cand], nodes=nodes,
                                         plans=plan, deadline_at=deadline_at)
            except pc.PlnChainerError as exc:
                not_scored.append({"name": cand, "reason": f"derivation did not finish: {exc}"})
                status[cand].update(status="failed", message=str(exc))
                continue
            s = table.status.get(cand)
            tables[cand] = table
            status[cand].update(status="complete" if (s is None or s.complete) else "partial",
                                queue=s.queue if s else 0, task_queue=s.task_queue if s else 0,
                                attempts=s.attempts if s else 0, beliefs=list(s.beliefs) if s else [0, 0],
                                tasks_left=list(s.tasks_left) if s else [0, 0], routes=s.routes if s else 0)
        t4 = time.perf_counter()

        # the read-out
        relevant_set = set(relevant_nodes)
        self._biomarkers = set(relevant_biomarkers)
        link_by_id = {l.id: l for l in links}
        items: list[dict] = []
        for cand, table in tables.items():
            try:
                item = self._item(ev, cand, table, relevant_set, targets, mortality_in_score, approved, link_by_id, sources,
                                  disease, status[cand]["status"] == "complete")
            except pc.PlnChainerError as exc:          # one candidate's read-out never fails the others
                not_scored.append({"name": cand, "reason": f"the read-out did not finish: {exc}"})
                status[cand].update(status="failed", message=str(exc))
                continue
            if item is None:
                if cand in self._dropped_only:
                    gone = self._dropped_only[cand]
                    not_scored.append({"name": cand, "reason": f"its only counted route(s) were dropped: {gone[0]['reason']}",
                                       "dropped_routes": gone})
                    continue
                not_scored.append({"name": cand, "reason": self._no_count_reason(
                    cand, table, disease, mortality_in_score, out_by, in_by, targets, all_mechanisms, req.pc_groups, windows)})
                continue
            items.append(item)
        items.sort(key=lambda it: (-it["score"], it["name"]))
        blocked: list[dict] = []
        if self.safety is not None:
            # a blocked item leaves the ranked list for its own section, scored and explained; `items` is ranked without it
            blocked = [it for it in items if it["blocked"]]
            items = [it for it in items if not it["blocked"]]
            for rank, it in enumerate(blocked, start=1):
                it["section_if_not_blocked"] = it["section"]
                it["section"] = "blocked"
                it["rank"] = it["section_rank"] = rank
            for entry in not_scored:
                found = self._safety.get(entry["name"])
                if found:
                    entry["safety"] = [self._finding_out(f, None) for f in found]
        within: dict[str, int] = {}
        for rank, it in enumerate(items, start=1):
            it["rank"] = rank
            within[it["section"]] = within.get(it["section"], 0) + 1
            it["section_rank"] = within[it["section"]]
        t5 = time.perf_counter()

        complete = all(v["status"] in ("complete", "no_route") for v in status.values())
        translation = {link.detail["candidate"]: link.tier for link in links if link.kind == "translation"}
        names = self._display_names(ev)
        for entry in items + blocked + not_scored:
            entry["display_name"] = names.get(entry["name"], entry["name"])
        out = {
            "disease": req.disease, "disease_symbol": disease, "disease_targets": targets, "sex": req.sex,
            "pc_groups": list(req.pc_groups), "risk_window": req.risk_window, "windows": list(windows),
            "relevant_mechanisms": relevant, "relevant_biomarkers": relevant_biomarkers, "relevance": relevance,
            "items": items, "lifestyle": lifestyle, "screening": screening,
            "preventive_care": preventive_care,
            "not_scored": not_scored,
            "semantics": semantics(st.chain_confidence),
            "engine": {
                "runtime": "petta", "chainer": "pln", "complete": complete, "ranker": RANKER_VERSION,
                "ruleset": st.ruleset, "mapping": st.mapping, "chain_confidence": st.chain_confidence,
                "queue_size": st.queue_size, "rungs": st.rungs, "on_incomplete": st.on_incomplete,
                "leak": leak, "discount": discount, "links": len(links), "mortality_in_score": mortality_in_score,
                "candidates": status, "skipped": skipped, "warnings": warnings, "modelled_s": round(modelled, 4),
                "translation": translation,
                "shared_evidence": [{"study": sid, "links": [f"{l.src} -> {l.dst}" for l in ls]}
                                    for sid, ls in sorted(shared.items()) if len(ls) > 1],
                "timing_s": {"facts_and_links": round(t1 - t0, 4), "plan": round(t2 - t1, 4), "library": round(t3 - t2, 4),
                             "derive": round(t4 - t3, 4), "readout": round(t5 - t4, 4), "total": round(t5 - t0, 4)},
            },
        }
        if req.one_paper_one_unit:
            out["engine"]["one_paper_one_unit"] = {"papers": self._one_paper}
            out["semantics"]["one_paper_one_unit"] = ONE_PAPER_SEMANTICS
        if req.drugage_species:
            out["engine"]["drugage_policy"] = {
                "name": "signed_species_v1", "species": req.drugage_species, "halfsat": halfsat,
                "estimates": {c: signed[c] for c in sorted(pool) if c in signed}}
            out["semantics"]["animal_lifespan"] = (
                "Signed percent change averaged within PMID then across papers of the selected species. "
                "Confidence revises paper means of native row confidence. A zero estimate creates no route. "
                "Translation uses only the selected species' vertebrate status.")
        if self.safety is not None:
            from core.atlas_safety import SEMANTICS as SAFETY_SEMANTICS
            out["blocked"] = blocked
            out["semantics"]["patient_safety"] = SAFETY_SEMANTICS
            out["engine"]["safety"] = {"severity_table": safety_table,
                                       "findings": sum(len(v) for v in self._safety.values()),
                                       "candidates_with_findings": sorted(self._safety)}
        if self._policy is not None:
            # beside the default result, never in place of it: items[].tv_policy, tv_policy, engine.tv_policy
            from core import atlas_tv
            try:
                atlas_tv.apply(out, self._policy, self._two_sided)
            finally:
                # an engine policy (`pettachainer`) holds a process of its own for this request: stop it
                getattr(self._policy, "close", lambda: None)()
            failure = getattr(self._policy, "failure", None)
            if failure is not None:
                # the other engine stopped answering part-way (a deadline, a crash): a ranking that holds some of its
                # numbers and an error for the rest is not returned as that policy's ranking
                raise AtlasError(504 if getattr(failure, "kind", "") == "timeout" else 502, "tv_policy_failed",
                                 str(failure), kind=getattr(failure, "kind", "runtime"), policy=self._policy.label)
        return out

    def _safety_findings(self, ev: Evaluate, pool: Sequence[str], links: list) -> dict:
        """candidate -> its safety findings (core/atlas_safety.engine_findings: the engine says which candidates each patient
        fact triggers, and each severity's truth value from atlas-safety-tier), each relation given an evidence unit of its
        own after every link's and every null's, so a finding is stamp-disjoint from every route and a relation reached
        twice is one unit. Returns the severity table as the engine gave it."""
        from core import atlas_safety
        from core.pln_runner import ATLAS_SAFETY_FACTS_FILE, ATLAS_SAFETY_RULES_FILE
        texts = dict(self.blocks)
        found, table = atlas_safety.engine_findings(
            ev, self.safety["patient"], pool, parse_sexpr=pc.parse_sexpr, serialize=pc.serialize, truth=pc._truth,
            lab_units=self.safety.get("lab_units") or {}, facts_text=texts.get(ATLAS_SAFETY_FACTS_FILE, ""),
            rules_text=texts.get(ATLAS_SAFETY_RULES_FILE, ""), symbol_re=SYMBOL_RE)
        taken = [link.id for link in links] + [u for ns in self._nulls.values() for n in ns for u in n["units"]]
        next_unit = max(taken, default=0) + 1
        ids: dict[str, int] = {}
        for cand in sorted(found):
            for f in found[cand]:
                if f["unit"] not in ids:
                    ids[f["unit"]] = next_unit
                    next_unit += 1
                f["units"] = [ids[f["unit"]]]
        self._safety = found
        return table

    @staticmethod
    def _finding_out(f: dict, route: Optional[dict]) -> dict:
        out = {k: f[k] for k in ("severity", "blocks", "strength", "confidence", "trigger", "patient_fact", "unit", "units",
                                 "atom", "file", "rule", "truth_rule")}
        out["superseded"] = f.get("superseded")
        if route is not None:
            out["combined"] = bool(route["combined"])
        return out

    @staticmethod
    def _relevance(ev: Evaluate, pc_groups: Sequence[str], windows: Sequence[str], targets: Sequence[str]) -> dict:
        """Which requested PC row made each relevant mechanism and biomarker relevant, and which rows name the disease (or a
        subtype) a cause of death: the facts the read-out rule's relevance used, so an explanation can name them. Read with
        the same patterns as atlas-relevant-mechanism / atlas-relevant-biomarker / atlas-cause-of-death; descriptive only."""
        mechanisms: list[dict] = []
        biomarkers: list[dict] = []
        death: list[dict] = []
        for g in pc_groups:
            for w in windows:
                for m in ev(f"(atlas-relevant-mechanism &self {g} {w})"):
                    row = {"mechanism": m, "pc_group": g, "window": w}
                    if row not in mechanisms:
                        mechanisms.append(row)
                for head in ("PCAssociatedDisease", "PCMechanism"):
                    for raw in ev(f"(match &self (, (BiomarkerRelevance $b $c) ({head} {g} {w} $c)) (B $b $c))"):
                        tree = pc.parse_sexpr(raw)
                        if isinstance(tree, tuple) and len(tree) == 3:
                            row = {"biomarker": str(tree[1]), "condition": str(tree[2]), "pc_group": g, "window": w,
                                   "via": head}
                            if row not in biomarkers:
                                biomarkers.append(row)
                for d in ev(f"(match &self (PCCauseOfDeath {g} {w} $d) $d)"):
                    if d in targets:
                        row = {"disease": d, "pc_group": g, "window": w}
                        if row not in death:
                            death.append(row)
        return {"mechanisms": mechanisms, "biomarkers": biomarkers, "cause_of_death": death}

    @staticmethod
    def _display_names(ev: Evaluate) -> dict[str, str]:
        """{symbol: human name} from the knowledge base's (DisplayName <Symbol> "<INN>") atoms."""
        out: dict[str, str] = {}
        for raw in ev('(match &self (DisplayName $s $n) (D $s $n))'):
            tree = pc.parse_sexpr(raw)
            if isinstance(tree, tuple) and len(tree) == 3:
                out.setdefault(str(tree[1]), str(tree[2]).strip('"'))
        return out

    # -- one candidate
    def _route_out(self, r: Any, link_by_id: dict, sources: dict, kind: str, relevant: set) -> dict:
        ids = set(r.stamp)
        evidence: list[dict] = []
        for a, b in zip(r.path, r.path[1:]):
            link = next((link_by_id[i] for i in ids if i in link_by_id and link_by_id[i].src == a and link_by_id[i].dst == b), None)
            if link is None:
                continue
            base = pln_trace._evidence(link)           # kind, file:line, tier, DrugAge rows and papers
            src = sources.get(link.source)
            translation = link.kind == "translation"
            entry = {"from": link.src, "to": link.dst, "sign": link.sign, "strength": link.strength,
                     "confidence": link.confidence, "evidence_id": link.id, "kind": base["kind"],
                     "source": src.kind if src else ("DrugAge" if link.kind == "drugage" else
                                                     TRANSLATION_SOURCE if translation else None),
                     "reference": src.reference if src else (
                         f"atlas-translation: the animal -> human hop of {link.detail.get('candidate')}" if translation
                         else (", ".join(base.get("papers") or ()) or None)),
                     "tier": src.category if src else base.get("tier"),
                     "file": None if link.kind == "drugage" else (link.source or None)}
            if base.get("rows"):
                entry["rows"] = list(base["rows"])
            if base.get("papers"):
                entry["papers"] = list(base["papers"])
            if self._studies.get(link.id):
                entry["study"] = list(self._studies[link.id])
            evidence.append(entry)
        units = sorted({self._units.get(i, i) for i in r.stamp})
        return {"nodes": list(r.path), "sign": r.sign, "strength": r.strength, "confidence": r.confidence, "hops": r.hops,
                "kind": kind, "through": [n for n in r.path[1:-1] if n in relevant], "stamp": list(r.stamp),
                "units": units, "combined": False, "evidence": evidence}

    @staticmethod
    def _order_key(route: dict) -> tuple:
        return (-route["strength"] * route["confidence"], -route["confidence"], route["hops"], tuple(route["stamp"]))

    def _combine(self, ev: Evaluate, routes: list[dict]) -> Optional[dict]:
        """lib_pln's Truth_Revision over the routes with disjoint evidence units, best first (atlas-combine); marks the
        routes taken."""
        if not routes:
            return None
        ordered = sorted(routes, key=self._order_key)
        parts = " ".join(f"(AtlasRoute {i} (stv {pc.fnum(r['strength'])} {pc.fnum(r['confidence'])}) "
                         f"({' '.join(str(x) for x in r.get('units', r['stamp']))}))" for i, r in enumerate(ordered))
        out = ev(f"(atlas-combine ({parts}))")
        if len(out) != 1:
            raise pc.PlnChainerError(f"atlas-combine gave {len(out)} results; exactly one is a conclusion")
        tree = pc.parse_sexpr(out[0])
        if not (isinstance(tree, tuple) and len(tree) == 4 and tree[0] == "AtlasCombined"):
            raise pc.PlnChainerError(f"atlas-combine did not combine: {out[0][:120]}")
        s, c = pc._truth(tree[1])
        if s is None or c is None:
            raise pc.PlnChainerError(f"atlas-combine gave a truth value that is not a number: {out[0][:120]}")
        used = sorted(int(i) for i in tree[3])
        for i in used:
            ordered[i]["combined"] = True
        return {"strength": s, "confidence": c, "routes": len(used), "stamp": [int(x) for x in tree[2]]}

    @staticmethod
    def _side_value(ev: Evaluate, sb: float, cb: float, sr: float, cr: float, routes: int) -> tuple[float, str]:
        """(value, read_out): `atlas-side-value` of a best-route and a revised truth value, and which one it came from."""
        out = ev(f"(atlas-side-value (stv {pc.fnum(sb)} {pc.fnum(cb)}) (stv {pc.fnum(sr)} {pc.fnum(cr)}))")
        value = pc.number(out[0]) if len(out) == 1 else None
        if value is None:
            raise pc.PlnChainerError(f"atlas-side-value did not give a number: {out!r}")
        from_revision = abs(value - sr * cr) <= abs(value - sb * cb) and routes > 1
        return value, "revision" if from_revision else "best_route"

    @staticmethod
    def _revise_nulls(ev: Evaluate, s: float, c: float, stamp: Sequence[int], nulls: Sequence[dict]) -> dict:
        """lib_pln's Truth_Revision of one protective conclusion with the nulls it is stamp-disjoint from
        (`atlas-revise-nulls`); `nulls` names the PMIDs revised in."""
        parts = " ".join(f"(AtlasNull N{k} {n['tier']} ({' '.join(str(u) for u in n['units'])}))" for k, n in enumerate(nulls))
        out = ev(f"(atlas-revise-nulls (AtlasCombined (stv {pc.fnum(s)} {pc.fnum(c)}) ({' '.join(str(x) for x in stamp)}) "
                 f"(S)) ({parts}))")
        tree = pc.parse_sexpr(out[0]) if len(out) == 1 else None
        if not (isinstance(tree, tuple) and len(tree) == 4 and tree[0] == "AtlasCombined"):
            raise pc.PlnChainerError(f"atlas-revise-nulls did not revise: {out!r}"[:200])
        s2, c2 = pc._truth(tree[1])
        if s2 is None or c2 is None:
            raise pc.PlnChainerError(f"atlas-revise-nulls gave a truth value that is not a number: {out[0][:120]}")
        used = sorted(int(str(i)[1:]) for i in tree[3] if str(i).startswith("N"))
        return {"strength": s2, "confidence": c2, "value": s2 * c2, "nulls": [nulls[k]["pmid"] for k in used]}

    def _side(self, ev: Evaluate, routes: list[dict], nulls: Sequence[dict] = ()) -> Optional[dict]:
        """One side's conclusion: the best single route, the revision of the stamp-disjoint routes (`_combine`), and the
        side's value, max of their s * c (`atlas-side-value`). With `nulls` (the protective side only), each of the two is
        first revised with the nulls it is stamp-disjoint from (`_revise_nulls`), and the value is the max of the results;
        `supportive_value` / `supportive_read_out` are the side before the nulls. `strength` / `confidence` are those of
        the one the value comes from (`read_out`), so value = strength * confidence."""
        revised = self._combine(ev, routes)
        if revised is None:
            return None
        best = sorted(routes, key=self._order_key)[0]
        sb, cb, sr, cr = best["strength"], best["confidence"], revised["strength"], revised["confidence"]
        value, read_out = self._side_value(ev, sb, cb, sr, cr, revised["routes"])
        side = {"read_out": read_out,
                "best_route": {"strength": sb, "confidence": cb, "value": sb * cb, "nodes": list(best["nodes"])},
                "revision": {"strength": sr, "confidence": cr, "value": sr * cr, "routes": revised["routes"]},
                "supportive_value": value, "supportive_read_out": read_out, "null_revision": None}
        s, c = (sr, cr) if read_out == "revision" else (sb, cb)
        if nulls:
            nb = self._revise_nulls(ev, sb, cb, best.get("units", best["stamp"]), nulls)
            nr = self._revise_nulls(ev, sr, cr, revised["stamp"], nulls)
            if nb["nulls"] or nr["nulls"]:
                value, read_out = self._side_value(ev, nb["strength"], nb["confidence"], nr["strength"], nr["confidence"],
                                                   revised["routes"])
                side["null_revision"] = {"best_route": nb, "revision": nr}
                side["read_out"] = read_out
                s, c = (nr["strength"], nr["confidence"]) if read_out == "revision" else (nb["strength"], nb["confidence"])
        return {"strength": s, "confidence": c, "value": value, **side}

    def _item(self, ev: Evaluate, cand: str, table: Any, relevant: set, targets: list, mortality_in_score: bool,
              approved: set, link_by_id: dict, sources: dict, disease: str, complete: bool) -> Optional[dict]:
        target_set = set(targets)
        disease_routes: list[dict] = []
        animal_routes: list[dict] = []
        for r in table.routes.get(cand, ()):
            if r.end == "State" and r.target in target_set and (r.hops == 1 or any(n in relevant for n in r.path[1:-1])):
                kind = ("direct" if r.hops == 1 else
                        "mechanistic" if any(n in relevant and n not in self._biomarkers for n in r.path[1:-1]) else "biomarker")
                disease_routes.append(self._route_out(r, link_by_id, sources, kind, relevant))
            elif r.target == MORTALITY and len(r.path) > 2 and r.path[1] == ANIMAL_LIFESPAN and r.path[2] == LIFESPAN:
                animal_routes.append(self._route_out(r, link_by_id, sources, "animal_lifespan", relevant))
        scored_animal = animal_routes if mortality_in_score else []
        nulls = self._nulls.get(cand, [])
        # a protective SURROGATE route (through a Biomarker_ node) that rests on the study of a null on the disease is
        # dropped: that study measured the outcome directly and found no effect, which supersedes the surrogate inference. A
        # direct (or mechanistic) route sharing the study stays, and the null is not revised against it (_side).
        dropped: list[dict] = []
        if nulls:
            kept: list[dict] = []
            for r in disease_routes:
                hit = next((n for n in nulls if set(r["units"]) & set(n["units"])), None)
                if hit is not None and r["sign"] == "Neg" and any(x.startswith(BIOMARKER_PREFIX) for x in r["nodes"][1:-1]):
                    dropped.append({"nodes": list(r["nodes"]), "sign": r["sign"], "strength": r["strength"],
                                    "confidence": r["confidence"], "kind": r["kind"], "units": r["units"],
                                    "null": hit["pmid"],
                                    "reason": (f"surrogate route superseded by a direct outcome result: it rests on the study "
                                               f"of the human null PMID {hit['pmid']} on {hit['disease']}, which measured the "
                                               f"outcome and found no effect")})
                else:
                    kept.append(r)
            disease_routes = kept
        if not disease_routes and not scored_animal:
            if dropped:
                self._dropped_only[cand] = dropped
            return None
        per_sign = {sg: [r for r in disease_routes + scored_animal if r["sign"] == sg] for sg in ("Neg", "Pos")}
        protective = self._side(ev, per_sign["Neg"], nulls)
        # a patient-safety finding is one more piece of harmful evidence, with its own evidence unit (core/atlas_safety.py)
        findings = self._safety.get(cand, []) if self.safety is not None else []
        safety_routes = [{"nodes": [cand, "PatientSafety"], "sign": "Pos", "strength": f["strength"],
                          "confidence": f["confidence"], "hops": 1, "kind": "safety", "stamp": list(f["units"]),
                          "units": list(f["units"]), "combined": False}
                         for f in findings if not f.get("superseded")]
        harmful = self._side(ev, per_sign["Pos"] + safety_routes)  # a null is no evidence about harm
        vn = protective["value"] if protective else 0.0
        vp = harmful["value"] if harmful else 0.0
        out = ev(f"(atlas-score {pc.fnum(vn)} {pc.fnum(vp)})")
        score = pc.number(out[0]) if len(out) == 1 else None
        if score is None:
            raise pc.PlnChainerError(f"atlas-score did not give a number for {cand}: {out!r}")
        drug_links = [link for link in table.links if link.src == cand and link.kind == "drugage"]
        animal = None
        if drug_links:
            by_sign = {r["sign"]: r for r in animal_routes}
            papers = sorted({p for link in drug_links for p in link.detail.get("papers", ()) if p})
            rows = sorted({r for link in drug_links for r in link.detail.get("rows", ())})
            animal = {"protective": _tv(by_sign["Neg"]["strength"], by_sign["Neg"]["confidence"]) if "Neg" in by_sign else None,
                      "harmful": _tv(by_sign["Pos"]["strength"], by_sign["Pos"]["confidence"]) if "Pos" in by_sign else None,
                      "in_score": bool(mortality_in_score and animal_routes),
                      "note": ("in the score through Mortality: the disease is a cause of death in a requested PC row"
                               if mortality_in_score else
                               "reported only: the disease is not a cause of death in the requested PC rows"),
                      "papers": papers, "rows": len(rows), "routes": animal_routes}
        item = {"name": cand, "rank": 0, "origin": "curated",
                "section": "treatment" if cand in approved else "investigational", "section_rank": 0,
                "score": score, "protective": protective, "harmful": harmful,
                "routes": sorted(disease_routes, key=self._order_key), "approved": cand in approved,
                "animal_lifespan": animal,
                "human_nulls": [_null_out(n, protective) for n in nulls], "dropped_routes": dropped,
                "evidence_kinds": _evidence_kinds(cand in approved, disease_routes, animal_routes, bool(nulls)),
                "complete": complete}
        if self.safety is not None:
            live = iter(safety_routes)
            item["safety"] = [self._finding_out(f, None if f.get("superseded") else next(live)) for f in findings]
            item["blocked"] = any(f["blocks"] and not f.get("superseded") for f in findings)
        if self.request.trace_level > 0 and table.encoding is not None:
            calls = [{"source": cand, "target": t, "answered": True, "expressions": set()}
                     for t in sorted({r["nodes"][-1] for r in disease_routes + scored_animal})]
            try:
                trace = pln_trace.build_trace(table, calls, lambda exprs: [ev(e) for e in exprs])
                if self._policy is not None:
                    pln_trace.add_policy(trace, self._policy)
                item["trace"] = pln_trace.limit_trace(trace, self.request.trace_level)
            except Exception as exc:                   # noqa: BLE001 - a trace never fails an answer
                item["trace"] = {"chainer": "pln", "error": f"{exc}"[:300], "conclusions": []}
        return item

    @staticmethod
    def _no_count_reason(cand: str, table: Any, disease: str, mortality_in_score: bool, out_by: dict, in_by: dict,
                         targets: Sequence[str], mechanisms: set, pc_groups: Sequence[str], windows: Sequence[str]) -> str:
        """Why a derived candidate has nothing to score, read off the UNPRUNED graph: its disease routes (if any) pass only
        irrelevant mechanisms, and/or its only other evidence is animal lifespan that does not enter the score."""
        routes = table.routes.get(cand, ())
        irrelevant = _irrelevant_reason(cand, disease, out_by, in_by, targets, mechanisms, pc_groups, windows)
        if any(r.target == MORTALITY for r in routes) and not mortality_in_score:
            animal = (f"its animal lifespan evidence does not enter the score: {disease} is not a cause of death in the "
                      f"requested PC rows")
            return f"{irrelevant}; {animal}" if irrelevant else f"only animal lifespan evidence, and {animal.split(': ', 1)[1]}"
        return irrelevant or f"no derived route to {disease} or a subtype passes through a relevant mechanism"


def _null_out(null: dict, protective: Optional[dict]) -> dict:
    """One human null of an item: its PMID, tier, truth value and evidence units, and whether it was revised into the
    protective conclusion the value reads (`applied`), with the reason when it was not."""
    out = {k: null[k] for k in ("pmid", "disease", "tier", "strength", "confidence", "units", "same_study", "atom")}
    revised = (protective or {}).get("null_revision")
    if protective is None:
        out.update(applied=False, reason="no protective route to revise")
    elif revised is not None and null["pmid"] in revised[protective["read_out"]]["nulls"]:
        out.update(applied=True, reason=None)
    else:
        out.update(applied=False, reason="it rests on the same study as the protective conclusion read out, so it is not "
                                         "independent of it")
    return out


def _evidence_kinds(approved: bool, disease_routes: list[dict], animal_routes: list[dict], human_null: bool = False) -> list[str]:
    """What the atlas v2 baseline sorts on, sign-aware: a kind ending in `_harm` is Pos (harmful) evidence. Descriptive: the
    score never reads it. Order: approved, human_trial(_harm), human_null, human_cohort(_harm), drugage(_harm),
    mechanistic(_harm), biomarker(_harm)."""
    have: set[str] = {"human_null"} if human_null else set()
    for r in disease_routes:
        harm = "_harm" if r["sign"] == "Pos" else ""
        if r["kind"] == "direct" and r["evidence"]:
            first = r["evidence"][0]
            if first["source"] in LABEL_SOURCES:
                continue
            if first["tier"] in HUMAN_TRIAL_CATEGORIES:
                have.add("human_trial" + harm)
            elif first["tier"] in HUMAN_COHORT_CATEGORIES:
                have.add("human_cohort" + harm)
        elif r["kind"] in ("mechanistic", "biomarker"):
            have.add(r["kind"] + harm)
    for r in animal_routes:
        have.add("drugage" + ("_harm" if r["sign"] == "Pos" else ""))
    order = ["human_trial", "human_trial_harm", "human_null", "human_cohort", "human_cohort_harm", "drugage", "drugage_harm",
             "mechanistic", "mechanistic_harm", "biomarker", "biomarker_harm"]
    return (["approved"] if approved else []) + [k for k in order if k in have]


# ── the parent side ─────────────────────────────────────────────────────────────

def rank_atlas(request: AtlasRequest, *, kb_files: Optional[Sequence[Path]] = None, data_dir: Optional[Path] = None,
               drugage_source: Optional[Path] = None, settings: Optional[pc.ChainSettings] = None,
               deadline_s: Optional[float] = None, tier_overrides: Optional[dict] = None, fetcher: Any = None) -> dict:
    """The ranking of `request` (the contract's output JSON), or AtlasError.

    Service requests load the whole KB. Explicit `kb_files` or `data_dir` isolate evaluations. `drugage_source` is the file the rows of the
    candidates are taken from (default: build/drugage_etl.metta; missing, a 503 `atlas_kb_missing`); `settings` the
    chainer's (default: the configured queue schedule, restricted rules; tests force small queues here); `deadline_s` the budget of the PeTTa child
    (default 0.9 x PLN_QUERY_TIMEOUT_SECONDS, so the child stops with a named error before the worker would be killed).
    `fetcher` (an `atlas_sources.Fetcher`) is the audit mode's source access (default: the configured one,
    `atlas_audit.make_fetcher`); the tests pass one with a mock transport.
    `tier_overrides` ({EvidenceCategory: confidence in (0, 1)}) replaces `(evidence-confidence <Tier>)` for this run only: the
    comparison harness's sensitivity rows. Python callers only; the HTTP route has no way to set it."""
    from core import pln_runner
    from core.metta_runtime import MettaRuntimeError, get_runtime

    request.validate()
    tier_overrides = _validated_overrides(tier_overrides)
    if not get_runtime().available():
        raise AtlasError(503, "petta_unavailable",
                         "the atlas ranker runs on PeTTa with the pln chainer, and PeTTa is not available on this server "
                         "(SWI-Prolog >= 9.3, janus-swi and the PeTTa checkout; see API.md, 'The PeTTa runtime'). There is "
                         "no fallback to the legacy chainer's numbers.")
    # Never rediscover the original files behind a held-out or fixture snapshot.
    directory = data_dir or ATLAS_DATA_DIR
    files = list(kb_files) if kb_files is not None else pln_runner.atlas_stack(directory)
    application = kb_files is None and directory is None
    if application:
        from core.knowledge_base import full_kb_paths
        files = full_kb_paths(files)
    patient = vocab = None
    if request.patient is not None:
        # the patient block: read and resolved here, by tables (no lookup); its facts go to the engine only as the
        # arguments of the safety calls, never into the loaded text (core/atlas_safety.py)
        from core import atlas_safety
        vpath = ATLAS_SAFETY_VOCABULARY_PATH or _beside(data_dir or ATLAS_DATA_DIR, "safety_vocabulary.json")
        try:
            vocab = atlas_safety.load_vocabulary(vpath)
        except (OSError, ValueError):
            raise AtlasError(503, "atlas_kb_missing", "the patient-safety tables are not on this server "
                             "(data/atlas/safety_vocabulary.json; scripts/atlas/build_safety.py render)") from None
        try:
            patient = atlas_safety.read_patient(request.patient, request.sex, vocab)
        except atlas_safety.SafetyError as exc:
            raise AtlasError(422, "invalid_patient", str(exc)) from None
        files = files + pln_runner.atlas_safety_files(data_dir or ATLAS_DATA_DIR)
    plan = None
    extra: list[tuple[str, str]] = []
    if request.candidates is not None:
        # the caller's names -> KB symbols, by tables; in audit mode a name the knowledge base has no record of gets its
        # evidence built now, as one more block of this request's knowledge base (core/atlas_audit.py)
        from core import atlas_audit
        from core.atlas_sources import Fetcher
        plan = atlas_audit.plan(request.candidates, request.disease, read_stack(files),
                                fetcher=(fetcher or atlas_audit.make_fetcher()) if request.audit else Fetcher("off"),
                                drugage_source=drugage_source or ATLAS_DRUGAGE_SOURCE, add_to_pool=request.audit,
                                names_path=ATLAS_NAMES_PATH or _beside(data_dir or ATLAS_DATA_DIR, "compound_names.json"),
                                areas_path=ATLAS_RISK_AREAS_PATH or _beside(data_dir or ATLAS_DATA_DIR, "risk_areas.json"))
        if plan.block is not None:
            extra.append(plan.block)
        request = dataclasses.replace(request, candidates=tuple(plan.symbols))
    # Backtests replace files in the complete manifest before calling us.
    # Respect the snapshot's own DrugAge path, even if it is a temporary copy.
    snapshot_table = next((p for p in files if p.name == "drugage_etl.metta"), None)
    if application or snapshot_table is not None:
        blocks, info = assemble_application(files, drugage_source or ATLAS_DRUGAGE_SOURCE or snapshot_table, extra)
    else:
        blocks, info = assemble_kb(files, drugage_source or ATLAS_DRUGAGE_SOURCE, extra)
    if not any(name == pln_runner.ATLAS_RANKING_FILE for name, _ in blocks):
        raise AtlasError(503, "atlas_kb_missing", f"the stack does not hold {pln_runner.ATLAS_RANKING_FILE}, the read-out rule")
    original_tiers: dict[str, float] = {}
    if tier_overrides:
        blocks, original_tiers = apply_tier_overrides(blocks, tier_overrides)
    blocks = load_order(blocks)
    version = kb_version(blocks)
    curated_version = kb_version([b for b in blocks if b[0] not in {n for n, _ in extra}]) if extra else version
    st = settings or default_settings(trace=request.trace_level > 0)
    if request.trace_level > 0 and not st.trace:
        st = dataclasses.replace(st, trace=True)
    if deadline_s is None:
        budget = pc.request_budget_s()
        deadline_s = _DEADLINE_SHARE * budget if budget > 0 else None
    safety = None
    engine_blocks = blocks
    if patient is not None:
        from core import atlas_safety
        safety = {"patient": patient, "lab_units": vocab.get("lab_units") or {}}
        meds = [sym for sym, _ in patient.medication_calls()]
        engine_blocks = [(n, atlas_safety.prune_facts(t, request.candidates, meds))
                         if n == pln_runner.ATLAS_SAFETY_FACTS_FILE else (n, t) for n, t in blocks]
    step = AtlasStep(request, blocks, st, deadline_s=deadline_s, tier_overrides=tier_overrides,
                     original_tiers=original_tiers, safety=safety)
    kb_text = engine_text(engine_blocks)
    started = time.monotonic()
    try:
        get_runtime().run_program(kb_text, ["!(atlas-disease-target &self Nothing)"], deadline_s=deadline_s,
                                         after_load=step)
    except MettaRuntimeError as exc:
        if exc.kind == "timeout":
            raise AtlasError(504, "pln_timeout", str(exc)) from None
        if exc.kind == "unavailable":
            raise AtlasError(503, "petta_unavailable", str(exc)) from None
        raise AtlasError(502, "runtime_error", str(exc), kind=exc.kind) from None
    result = step.result
    if not isinstance(result, dict):
        raise AtlasError(502, "runtime_error", "the PeTTa child returned no ranking")
    if "error" in result:
        err = dict(result["error"])
        raise AtlasError(int(err.pop("status", 502)), str(err.pop("code", "runtime_error")), str(err.pop("message", "")), **err)
    engine = result["engine"]
    engine["kb_version"] = version
    engine["curated_kb_version"] = curated_version
    engine["kb_files"] = [name for name, _ in blocks]
    engine.update(info)
    engine["tier_overrides"] = dict(tier_overrides or {})
    engine["timing_s"]["request"] = round(time.monotonic() - started, 4)
    if request.require_complete and not engine["complete"]:
        bad = {k: v for k, v in engine["candidates"].items() if v.get("status") not in ("complete", "no_route")}
        raise AtlasError(502, "atlas_incomplete",
                         f"the derivation of {len(bad)} candidate(s) did not complete ({', '.join(sorted(bad))}); an incomplete "
                         f"ranking is not returned as complete. Send require_complete=false to get it flagged, or fewer "
                         f"candidates", candidates=bad, kb_version=version)
    if plan is not None:
        from core import atlas_audit
        result = atlas_audit.finish(plan, result, audit=request.audit)
    if patient is not None:
        from core import atlas_safety
        atlas_safety.decorate(result, vocab)
        result["patient_safety"] = atlas_safety.patient_summary(patient, result, vocab, plan)
    from core.atlas_explain import explain_ranking
    return explain_ranking(result)       # additive plain-language `explanation` per item, from the item's own fields


def _beside(data_dir: Optional[Path], name: str) -> Optional[Path]:
    """The table of that name beside another data directory's atlas files (a test's fixture KB brings its own name and
    risk-area tables, or none); None for the repository's own data/atlas/."""
    return None if data_dir is None else Path(data_dir) / name


def rank(request: dict, *, tier_overrides: Optional[dict] = None, reliability: Optional[dict] = None,
         **kwargs: Any) -> dict:
    """The contract's output for a request dict (the comparison harness's entry point, scripts/atlas/eval/ranker_client.py).
    Raises AtlasError. `tier_overrides` is a research knob of this Python call only (see `rank_atlas`)."""
    if reliability is not None:
        from ontology.valuation import factors
        if tier_overrides is not None:
            raise ValueError("Choose reliability or tier_overrides, never both")
        validated = factors(reliability)
        if any(key.startswith("selection.") for key in reliability):
            raise ValueError("GenAge selection reasons are not Atlas evidence categories")
        tier_overrides = {key: validated[key].value for key in reliability}
    result = rank_atlas(AtlasRequest.from_dict(request), tier_overrides=tier_overrides, **kwargs)
    if reliability is not None:
        result["engine"]["reliability"] = {key: dataclasses.asdict(validated[key]) for key in reliability}
    return result


def _validated_overrides(overrides: Optional[dict]) -> dict:
    out: dict[str, float] = {}
    for tier, value in (overrides or {}).items():
        if not SYMBOL_RE.match(str(tier)):
            raise AtlasError(422, "invalid_tier_overrides", f"{tier!r} is not an evidence category")
        v = float(value)
        if not 0.0 < v < 1.0:
            raise AtlasError(422, "invalid_tier_overrides", f"the override of {tier} must be in (0, 1); got {v}")
        out[str(tier)] = v
    return out


_TIER_EQ_RE = re.compile(r"^([ \t]*)\(=\s*\(\s*evidence-confidence\s+([A-Za-z0-9_\-]+)\s*\)\s*([-+0-9.eE]+)\s*\)", re.M)


def apply_tier_overrides(blocks: Sequence[tuple[str, str]], overrides: dict) -> tuple[list[tuple[str, str]], dict[str, float]]:
    """(blocks, original tiers): the `(= (evidence-confidence <Tier>) <c>)` equations rewritten to the overrides (a tier the
    table lacks is appended to the block that holds the table), and the numbers they replaced. In the text, before the load:
    under PeTTa a second equation would ADD an answer, not replace one."""
    from core.metta_runtime import read_tier_table
    original = {k: float(v) for k, v in read_tier_table("\n".join(t for _, t in blocks)).items()}
    out: list[tuple[str, str]] = []
    seen: set[str] = set()
    table_block = None
    for name, text in blocks:
        if _TIER_EQ_RE.search(text):
            table_block = table_block or name

            def sub(m: "re.Match") -> str:
                tier = m.group(2)
                if tier not in overrides:
                    return m.group(0)
                seen.add(tier)
                return f"{m.group(1)}(= (evidence-confidence {tier}) {pc.fnum(overrides[tier])})"
            text = _TIER_EQ_RE.sub(sub, text)
        out.append((name, text))
    extra = [t for t in overrides if t not in seen]
    if extra:
        idx = next((i for i, (n, _) in enumerate(out) if n == table_block), 0)
        name, text = out[idx]
        out[idx] = (name, text + "\n" + "\n".join(f"(= (evidence-confidence {t}) {pc.fnum(overrides[t])})" for t in extra) + "\n")
    return out, original


def rank_atlas_outcome(request: dict, **kwargs: Any) -> dict:
    """`rank_atlas` for the worker process (core/executor.py): a picklable {"ok": True, "response"} or {"ok": False, "error"}."""
    try:
        return {"ok": True, "response": rank_atlas(AtlasRequest.from_dict(request), **kwargs)}
    except AtlasError as exc:
        return {"ok": False, "error": exc.as_dict()}
