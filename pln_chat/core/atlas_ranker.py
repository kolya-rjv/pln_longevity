"""The atlas ranker: candidate interventions for one risk area, ranked by PLN truth values, each with its routes and evidence.

What it answers (docs/atlas_pln/CONTRACT.md)
--------------------------------------------
ALIS sends, for one risk, the disease, the sex, the contributing LinAge2 PC groups (strongest first) and optionally the risk
window. The ranker returns the candidates of the disease's pool (`CandidateFor`), each scored by the ONE read-out rule of the
contract:

* the relevant mechanisms are the `PCMechanism` of the given PC groups in the given window plus `UnspecifiedWindow` (the rows
  whose window ALIS's transcription of the LinAge2 table leaves unspecified; every window when none is given);
* a route counts when it ends at the disease or a subtype (`Inheritance <subtype> <disease>`) and either passes through a
  relevant mechanism or is a direct compound -> disease link;
* the routes are conclusions of the existing `pln` chainer (core/pln_chainer.py: patham9's `PLN.Derive` on PeTTa, the same
  encoding, the same completeness test and queue schedule; no second chainer);
* stamp-disjoint routes of one sign are combined by lib_pln's own `Truth_Revision`, evaluated by the library in the PeTTa
  child (`atlas-combine` in atlas_ranking.metta); a route that shares a link with one already taken is left out (routes that
  share a link are not independent evidence), so the best of them stands. "Best" is the rank-score convention, s * c (ties:
  higher confidence, fewer hops, the stamp);
* score = s_Neg * c_Neg - s_Pos * c_Pos (`atlas-score`, evaluated by the engine). Neg = protective (lowers the disease).

Animal lifespan evidence (DrugAge, folded per paper by ontology/drugage_fold.py through the chainer's own lift) is reported per
item as its own block (`animal_lifespan`). It enters the score only when the disease is a cause of death in one of the
requested PC rows (`PCCauseOfDeath <pc> <window> <disease>`): its Mortality conclusion then counts as one more route of its sign
(it is stamp-disjoint from every disease route: its evidence ids are its own). The output says which (`in_score`).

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
unfinished candidate is listed in `not_scored` with the reason, and `engine.complete` is false.

Runtime
-------
The ranker always runs on PeTTa with the pln chainer, for its own run only: it asks `metta_runtime.get_runtime("petta")`
directly and builds its own `ChainSettings`; it never reads or changes `PLN_RUNTIME`/`PLN_CHAINER`, so every other route keeps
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

__all__ = [
    "RANKER_VERSION", "AtlasError", "AtlasRequest", "AtlasStep", "rank_atlas", "rank_atlas_outcome", "prune_links",
    "kb_version", "load_order", "assemble_kb", "rank", "apply_tier_overrides", "effect_sources", "default_settings", "WINDOWS",
]

RANKER_VERSION = "atlas-ranker/1"
#: risk_window -> the window symbols whose rows count
#: (UnspecifiedWindow: the rows whose window ALIS's transcription leaves unspecified, not verified against Supplementary
#: Table 5; workstream A's addition; counting them for either window is an assumption)
WINDOWS: dict[Optional[str], tuple[str, ...]] = {"early": ("EarlyWindow", "UnspecifiedWindow"),
                                                 "late": ("LateWindow", "UnspecifiedWindow"),
                                                 None: ("EarlyWindow", "LateWindow", "UnspecifiedWindow")}
PC_GROUP_RE = re.compile(r"^PC([1-9][0-9]?)([MF])$")
SYMBOL_RE = re.compile(r"^[A-Za-z][A-Za-z0-9_]{0,120}$")
#: evidence categories that name human trials (epistemic_calibration.metta); a direct compound -> disease link whose source is
#: one of them, and not an FDA label, is `human_trial` in `evidence_kinds`
HUMAN_TRIAL_CATEGORIES = frozenset({"RCT_Human", "MultipleHumanTrials", "SingleHumanTrial"})
LABEL_SOURCES = frozenset({"FDALabel"})
LIFESPAN, MORTALITY = "Lifespan", "Mortality"
DRUGAGE_BLOCK = "atlas_drugage_slice"
#: the request budget share the step plans against (the executor kills the worker at the full budget)
_DEADLINE_SHARE = 0.9
_NO_ROW_CAP = 10_000_000
#: where the atlas data files are read from when a call names none (None: the repository root, pln_runner.ATLAS_STACK) and
#: which DrugAge file the candidates' rows come from (None: the build, else the committed sample). The tests point both at
#: tests/fixtures/atlas/; nothing else sets them.
ATLAS_DATA_DIR: Optional[Path] = None
ATLAS_DRUGAGE_SOURCE: Optional[Path] = None

SEMANTICS = {
    "sign": "Neg = protective (the intervention lowers the disease), Pos = harmful",
    "score": "s_Neg * c_Neg - s_Pos * c_Pos, evaluated by atlas-score (atlas_ranking.metta)",
    "combination": ("stamp-disjoint routes of one sign are revised with lib_pln's Truth_Revision, best (s * c) first; a route "
                    "that shares an evidence id with one already taken is left out (`combined: false`)"),
    "relevance": ("a route counts when it ends at the disease or a subtype and passes through a relevant mechanism "
                  "(PCMechanism of the requested PC groups in the requested window and UnspecifiedWindow), or is a direct "
                  "compound -> disease link"),
    "animal_lifespan": ("DrugAge rows folded per paper and chained to Mortality; in the score only when the disease is a "
                        "cause of death (PCCauseOfDeath) in a requested PC row, else reported only"),
    "pc_contributions": "accepted and not used: the contract's read-out rule has no weight per PC group",
    "strength_confidence": ("the pln chainer's: strength = product of the link strengths, confidence = the library's "
                            "c1*c2*... times 0.9 per extra hop (PLN_CHAIN_CONFIDENCE=legacy)"),
}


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
    #: restrict the pool to these names (the comparison harness); None = the whole pool
    candidates: Optional[tuple[str, ...]] = None
    #: 0 none, 1 the route, 2 + rule applications, 3 + evidence (core/pln_trace.py levels), per item
    trace_level: int = 0
    #: fail the request when any candidate's derivation is incomplete or refused (the default); False = report it
    require_complete: bool = True

    @classmethod
    def from_dict(cls, data: dict) -> "AtlasRequest":
        cands = data.get("candidates")
        return cls(disease=str(data.get("disease") or ""), sex=str(data.get("sex") or ""),
                   pc_groups=tuple(data.get("pc_groups") or ()), risk_window=data.get("risk_window"),
                   candidates=None if cands is None else tuple(cands), trace_level=int(data.get("trace_level") or 0),
                   require_complete=bool(data.get("require_complete", True)))

    def validate(self) -> None:
        """Refuse a malformed request (422) before anything runs. No request string ever reaches MeTTa text unless it
        matched one of these patterns."""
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
        for c in self.candidates or ():
            if not SYMBOL_RE.match(str(c)):
                raise AtlasError(422, "invalid_candidates", f"{c!r} is not a knowledge-base name")
        if not 0 <= self.trace_level <= 3:
            raise AtlasError(422, "invalid_trace_level", "trace_level is 0, 1, 2 or 3")


def default_settings(trace: bool = False) -> pc.ChainSettings:
    """The chainer settings of a request: the configured queue schedule and confidence mode, always the restricted rule set
    and the affine mapping (the research lanes are never reachable from a request)."""
    return dataclasses.replace(pc.settings_from_config(), ruleset="restricted", mapping="affine", trace=trace, demand=False)


# ── knowledge base assembly ─────────────────────────────────────────────────────

_CANDIDATE_RE = re.compile(r"^[ \t]*\(CandidateFor\s+[^\s()]+\s+([^\s()]+)\s*\)", re.M)


def assemble_kb(kb_files: Sequence[Path], drugage_source: Optional[Path] = None) -> tuple[list[tuple[str, str]], dict]:
    """(blocks, info): the stack's files as (name, text) in load order, then the DrugAge rows of every compound of any pool
    (ontology.drugage_selector, every row, no cap: the paper-level fold needs them all). Raises AtlasError(503) naming a
    missing file."""
    missing = [p.name for p in kb_files if not Path(p).is_file()]
    if missing:
        raise AtlasError(503, "atlas_kb_missing", f"the atlas stack is not complete on this server: missing {', '.join(missing)}",
                         missing=missing)
    blocks = [(Path(p).name, Path(p).read_text(encoding="utf-8")) for p in kb_files]
    compounds = sorted({m.group(1) for _, text in blocks for m in _CANDIDATE_RE.finditer(text)})
    info: dict = {"drugage_source": None, "drugage_rows": 0}
    if compounds:
        from ontology.drugage_selector import BUILD_DRUGAGE, SAMPLE_DRUGAGE, build_drugage_slice
        source = drugage_source
        if source is None:
            source = BUILD_DRUGAGE if BUILD_DRUGAGE.exists() else (SAMPLE_DRUGAGE if SAMPLE_DRUGAGE.exists() else None)
        if source is not None and Path(source).exists():
            text, rows = build_drugage_slice(compounds, best_per_compound=False, limit=_NO_ROW_CAP, source=Path(source))
            info = {"drugage_source": Path(source).name, "drugage_rows": len(rows)}
            if rows:
                blocks.append((DRUGAGE_BLOCK, text))
    return blocks, info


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
    `Lifespan -> Mortality`. An over-approximation of the counted routes (the rule is applied to every derived route again);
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
        lifespan = animal and ((link.src == candidate and link.kind == "drugage") or (link.src == LIFESPAN and link.dst == MORTALITY))
        if direct or through or lifespan:
            keep.append(link)
    return keep


# ── the step that runs in the PeTTa child ───────────────────────────────────────

Evaluate = Callable[[str], list]


def _tv(s: float, c: float) -> dict:
    return {"strength": s, "confidence": c}


class AtlasStep:
    """`run_program(..., after_load=step)`: everything the ranking needs, in the child, after the stack is loaded."""

    def __init__(self, request: AtlasRequest, blocks: Sequence[tuple[str, str]], settings: pc.ChainSettings,
                 deadline_s: Optional[float] = None, tier_overrides: Optional[dict] = None,
                 original_tiers: Optional[dict] = None) -> None:
        self.request = request
        #: research only (`rank(..., tier_overrides=)`): {EvidenceCategory: confidence}; never set by the HTTP route
        self.tier_overrides = dict(tier_overrides or {})
        self.original_tiers = dict(original_tiers or {})
        self.blocks = tuple(blocks)
        self.settings = settings
        self.deadline_s = deadline_s
        self.result: Optional[dict] = None

    def __call__(self, engine: Any) -> dict:
        try:
            out = self._rank(engine)
        except AtlasError as exc:
            out = {"error": exc.as_dict()}
        return json.loads(json.dumps(out, default=str))

    def receive(self, stats: dict) -> None:
        self.result = stats.get("chain")

    # -- helpers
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
                    labels.setdefault(" ".join(label.casefold().split()), str(tree[1]))
        asked = req.disease.strip()
        disease = asked if (SYMBOL_RE.match(asked) and asked in known) else labels.get(" ".join(asked.casefold().split()))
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
        targets = self._symbols(ev, f"(atlas-disease-target &self {disease})")
        if disease not in targets:
            targets.insert(0, disease)
        mortality_in_score = any(ev(f"(atlas-cause-of-death &self {g} {w} {t})")
                                 for g in req.pc_groups for w in windows for t in targets)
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
        not_scored: list[dict] = []
        if req.candidates is not None:
            wanted = list(dict.fromkeys(req.candidates))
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

        # the links, read off the space with the knowledge base's own functions (the chainer's reader)
        sources, problems = effect_sources(self.blocks)
        links, skipped, nodes = pc.collect_links(ev, self.blocks, caller_blocks=(), drugage_fold=st.drugage_fold,
                                                 zero_rows=st.drugage_zero_rows)
        warnings = list(problems)
        if self.tier_overrides:
            # a link whose EffectSource names an overridden tier gets the override in place of that tier, scaled the same way
            # when its confidence is a documented calibration of the tier (c = k x tier); the tier table itself was rewritten
            # in the text before the load (`apply_tier_overrides`), which covers the DrugAge lift and every stored call
            for link in links:
                src = sources.get(link.source)
                if src is None or src.category not in self.tier_overrides:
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
        t1 = time.perf_counter()

        # plan every candidate's derivation before the library is loaded
        out_by = pc.out_edges(links)
        in_by = _in_edges(links)
        status: dict[str, dict] = {}
        plans: dict[str, tuple[list, list]] = {}
        modelled = 0.0
        for cand in pool:
            if cand not in out_by:
                not_scored.append({"name": cand, "reason": "no Effect link and no DrugAge row for it in the knowledge base"})
                status[cand] = {"status": "no_route", "links": 0}
                continue
            sub = prune_links(links, cand, relevant, targets, out_by=out_by, in_by=in_by)
            if not sub:
                reaches = _forward(out_by, [cand]) & set(targets)
                if reaches:
                    on_way = sorted(_forward(out_by, [cand]) & _backward(in_by, targets) & all_mechanisms)
                    reason = (f"its routes to {disease} pass only through mechanisms not relevant to "
                              f"{', '.join(req.pc_groups)} in {' and '.join(windows)}" + (f" ({', '.join(on_way)})" if on_way else ""))
                else:
                    reason = f"no route from it reaches {disease} or a subtype"
                not_scored.append({"name": cand, "reason": reason})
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
        relevant_set = set(relevant)
        link_by_id = {l.id: l for l in links}
        items: list[dict] = []
        for cand, table in tables.items():
            item = self._item(ev, cand, table, relevant_set, targets, mortality_in_score, approved, link_by_id, sources,
                              disease, status[cand]["status"] == "complete")
            if item is None:
                not_scored.append({"name": cand, "reason": self._no_count_reason(cand, table, disease, mortality_in_score)})
                continue
            items.append(item)
        items.sort(key=lambda it: (-it["score"], it["name"]))
        for rank, it in enumerate(items, start=1):
            it["rank"] = rank
        t5 = time.perf_counter()

        complete = all(v["status"] in ("complete", "no_route") for v in status.values())
        return {
            "disease": req.disease, "disease_symbol": disease, "disease_targets": targets, "sex": req.sex,
            "pc_groups": list(req.pc_groups), "risk_window": req.risk_window, "windows": list(windows),
            "relevant_mechanisms": relevant, "items": items, "lifestyle": lifestyle, "screening": screening,
            "preventive_care": preventive_care,
            "not_scored": not_scored,
            "semantics": SEMANTICS,
            "engine": {
                "runtime": "petta", "chainer": "pln", "complete": complete, "ranker": RANKER_VERSION,
                "ruleset": st.ruleset, "mapping": st.mapping, "chain_confidence": st.chain_confidence,
                "queue_size": st.queue_size, "rungs": st.rungs, "on_incomplete": st.on_incomplete,
                "leak": leak, "discount": discount, "links": len(links), "mortality_in_score": mortality_in_score,
                "candidates": status, "skipped": skipped, "warnings": warnings, "modelled_s": round(modelled, 4),
                "timing_s": {"facts_and_links": round(t1 - t0, 4), "plan": round(t2 - t1, 4), "library": round(t3 - t2, 4),
                             "derive": round(t4 - t3, 4), "readout": round(t5 - t4, 4), "total": round(t5 - t0, 4)},
            },
        }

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
            entry = {"from": link.src, "to": link.dst, "sign": link.sign, "strength": link.strength,
                     "confidence": link.confidence, "evidence_id": link.id, "kind": base["kind"],
                     "source": src.kind if src else ("DrugAge" if link.kind == "drugage" else None),
                     "reference": src.reference if src else (", ".join(base.get("papers") or ()) or None),
                     "tier": src.category if src else base.get("tier"),
                     "file": None if link.kind == "drugage" else (link.source or None)}
            if base.get("rows"):
                entry["rows"] = list(base["rows"])
            if base.get("papers"):
                entry["papers"] = list(base["papers"])
            evidence.append(entry)
        return {"nodes": list(r.path), "sign": r.sign, "strength": r.strength, "confidence": r.confidence, "hops": r.hops,
                "kind": kind, "through": [n for n in r.path[1:-1] if n in relevant], "stamp": list(r.stamp),
                "combined": False, "evidence": evidence}

    @staticmethod
    def _order_key(route: dict) -> tuple:
        return (-route["strength"] * route["confidence"], -route["confidence"], route["hops"], tuple(route["stamp"]))

    def _combine(self, ev: Evaluate, routes: list[dict]) -> Optional[dict]:
        """lib_pln's Truth_Revision over the stamp-disjoint routes, best first (atlas-combine); marks the routes taken."""
        if not routes:
            return None
        ordered = sorted(routes, key=self._order_key)
        parts = " ".join(f"(AtlasRoute {i} (stv {pc.fnum(r['strength'])} {pc.fnum(r['confidence'])}) "
                         f"({' '.join(str(x) for x in r['stamp'])}))" for i, r in enumerate(ordered))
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

    def _item(self, ev: Evaluate, cand: str, table: Any, relevant: set, targets: list, mortality_in_score: bool,
              approved: set, link_by_id: dict, sources: dict, disease: str, complete: bool) -> Optional[dict]:
        target_set = set(targets)
        disease_routes: list[dict] = []
        animal_routes: list[dict] = []
        for r in table.routes.get(cand, ()):
            if r.end == "State" and r.target in target_set and (r.hops == 1 or any(n in relevant for n in r.path[1:-1])):
                disease_routes.append(self._route_out(r, link_by_id, sources, "direct" if r.hops == 1 else "mechanistic", relevant))
            elif r.target == MORTALITY and len(r.path) > 1 and r.path[1] == LIFESPAN:
                animal_routes.append(self._route_out(r, link_by_id, sources, "animal_lifespan", relevant))
        scored_animal = animal_routes if mortality_in_score else []
        if not disease_routes and not scored_animal:
            return None
        per_sign = {sg: [r for r in disease_routes + scored_animal if r["sign"] == sg] for sg in ("Neg", "Pos")}
        protective = self._combine(ev, per_sign["Neg"])
        harmful = self._combine(ev, per_sign["Pos"])
        sn, cn = (protective["strength"], protective["confidence"]) if protective else (0.0, 0.0)
        sp, cp = (harmful["strength"], harmful["confidence"]) if harmful else (0.0, 0.0)
        out = ev(f"(atlas-score (stv {pc.fnum(sn)} {pc.fnum(cn)}) (stv {pc.fnum(sp)} {pc.fnum(cp)}))")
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
        kinds: list[str] = []
        if cand in approved:
            kinds.append("approved")
        if any(r["kind"] == "direct" and r["evidence"] and r["evidence"][0]["tier"] in HUMAN_TRIAL_CATEGORIES
               and r["evidence"][0]["source"] not in LABEL_SOURCES for r in disease_routes):
            kinds.append("human_trial")
        if animal is not None:
            kinds.append("drugage")
        if any(r["kind"] == "mechanistic" for r in disease_routes):
            kinds.append("mechanistic")
        item = {"name": cand, "rank": 0, "score": score,
                "protective": _tv(sn, cn) if protective else None, "harmful": _tv(sp, cp) if harmful else None,
                "routes": sorted(disease_routes, key=self._order_key), "approved": cand in approved,
                "animal_lifespan": animal, "evidence_kinds": kinds, "complete": complete}
        if self.request.trace_level > 0 and table.encoding is not None:
            calls = [{"source": cand, "target": t, "answered": True, "expressions": set()}
                     for t in sorted({r["nodes"][-1] for r in disease_routes + scored_animal})]
            try:
                trace = pln_trace.build_trace(table, calls, lambda exprs: [ev(e) for e in exprs])
                item["trace"] = pln_trace.limit_trace(trace, self.request.trace_level)
            except Exception as exc:                   # noqa: BLE001 - a trace never fails an answer
                item["trace"] = {"chainer": "pln", "error": f"{exc}"[:300], "conclusions": []}
        return item

    @staticmethod
    def _no_count_reason(cand: str, table: Any, disease: str, mortality_in_score: bool) -> str:
        routes = table.routes.get(cand, ())
        if any(r.target == MORTALITY for r in routes) and not mortality_in_score:
            return (f"only animal lifespan evidence, and {disease} is not a cause of death in the requested PC rows, so it "
                    f"does not enter the score")
        return f"no derived route to {disease} or a subtype passes through a relevant mechanism"


# ── the parent side ─────────────────────────────────────────────────────────────

def rank_atlas(request: AtlasRequest, *, kb_files: Optional[Sequence[Path]] = None, data_dir: Optional[Path] = None,
               drugage_source: Optional[Path] = None, settings: Optional[pc.ChainSettings] = None,
               deadline_s: Optional[float] = None, tier_overrides: Optional[dict] = None) -> dict:
    """The ranking of `request` (the contract's output JSON), or AtlasError.

    `kb_files` (default `pln_runner.atlas_stack(data_dir)`) is the stack; `drugage_source` the DrugAge file the rows of the
    candidates are taken from (default: the build, else the committed sample); `settings` the chainer's (default: the
    configured queue schedule, restricted rules; tests force small queues here); `deadline_s` the budget of the PeTTa child
    (default 0.9 x PLN_QUERY_TIMEOUT_SECONDS, so the child stops with a named error before the worker would be killed).
    `tier_overrides` ({EvidenceCategory: confidence in (0, 1)}) replaces `(evidence-confidence <Tier>)` for this run only: the
    comparison harness's sensitivity rows. Python callers only; the HTTP route has no way to set it."""
    from core import pln_runner
    from core.metta_runtime import MettaRuntimeError, get_runtime, runtime_available_for

    request.validate()
    tier_overrides = _validated_overrides(tier_overrides)
    if not runtime_available_for("petta"):
        raise AtlasError(503, "petta_unavailable",
                         "the atlas ranker runs on PeTTa with the pln chainer, and PeTTa is not available on this server "
                         "(SWI-Prolog >= 9.3, janus-swi and the PeTTa checkout; see API.md, 'The PeTTa runtime'). There is "
                         "no fallback to the legacy chainer's numbers.")
    files = list(kb_files) if kb_files is not None else pln_runner.atlas_stack(data_dir or ATLAS_DATA_DIR)
    blocks, info = assemble_kb(files, drugage_source or ATLAS_DRUGAGE_SOURCE)
    if not any(name == pln_runner.ATLAS_RANKING_FILE for name, _ in blocks):
        raise AtlasError(503, "atlas_kb_missing", f"the stack does not hold {pln_runner.ATLAS_RANKING_FILE}, the read-out rule")
    original_tiers: dict[str, float] = {}
    if tier_overrides:
        blocks, original_tiers = apply_tier_overrides(blocks, tier_overrides)
    blocks = load_order(blocks)
    version = kb_version(blocks)
    st = settings or default_settings(trace=request.trace_level > 0)
    if request.trace_level > 0 and not st.trace:
        st = dataclasses.replace(st, trace=True)
    if deadline_s is None:
        budget = pc.request_budget_s()
        deadline_s = _DEADLINE_SHARE * budget if budget > 0 else None
    step = AtlasStep(request, blocks, st, deadline_s=deadline_s, tier_overrides=tier_overrides,
                     original_tiers=original_tiers)
    kb_text = "\n".join(text for _, text in blocks)
    started = time.monotonic()
    try:
        get_runtime("petta").run_program(kb_text, ["!(atlas-disease-target &self Nothing)"], deadline_s=deadline_s,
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
    return result


def rank(request: dict, *, tier_overrides: Optional[dict] = None, **kwargs: Any) -> dict:
    """The contract's output for a request dict (the comparison harness's entry point, scripts/atlas/eval/ranker_client.py).
    Raises AtlasError. `tier_overrides` is a research knob of this Python call only (see `rank_atlas`)."""
    return rank_atlas(AtlasRequest.from_dict(request), tier_overrides=tier_overrides, **kwargs)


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
