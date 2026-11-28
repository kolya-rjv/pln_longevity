# Atlas PLN ranker: the shared contract

Written 2026-11-28. Branch `atlas-pln` (work tree `../pln_longevity_atlas`), cut from `pln-reasoning-trace` 72de462.
Four workstreams build against this file in parallel, each on its own branch cut from `atlas-pln`. If a workstream must
change the contract, it says so in its report; it does not silently diverge.

## Goal

ALIS's Intervention Atlas (rejuve-bio/chatbot-ALIS, `app/services/atlas_v2.py`) ranks interventions for one risk area
with a fixed sort key. We build the piece the ALIS proposal calls "PLN scores every recommendation, with a trace":
a service that takes what the ALIS backend already sends for one risk, and returns candidate interventions ranked by
PLN truth values, each with the routes and evidence behind it. Plus a harness that compares it, blind, against the
atlas v2 ordering on the same candidate pool. Scope: **one risk area, cardiovascular disease**, both sexes.

Not ours, do not build: the clinician feedback loop (Kedist's `feedback-loop` branch of chatbot-ALIS already has it),
the atlas UI, the LLM summary, patient medication/contraindication checks (ownership not settled).

## Hard rules (every workstream)

1. Never touch `../pln_longevity` (branch linage2), `../pln_longevity_petta`, other work trees, or `main`. Never push.
   Commit only on your own branch, messages ending with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
2. The hyperon suite keeps its failure set: `PLN_RUNTIME=hyperon PLN_CHAINER=legacy` must fail exactly the ids in
   `docs/petta_migration/baseline/hyperon_failures_47130aa.txt` (run hyperon file by file: the in-process suite aborts
   at `test_hallmark_targeting.py` on the base too). New atlas files must not join `_INFERENCE_STACK` or any existing
   stack; they live in their own stack.
3. The atlas route runs on PeTTa with `PLN_CHAINER=pln` (the owner and Ben's sign-off for that is assumed for this
   work). It must not change the global defaults (`PLN_RUNTIME=hyperon`, `PLN_CHAINER=legacy`) for other routes.
4. No paid API calls (no OpenAI, no OpenRouter). Public data through the session's MCP tools (ChEMBL, Open Targets,
   PubMed, ClinicalTrials.gov, bioRxiv) or files already in `data/` is fine. Snapshot every external fact you use into a
   committed JSON under `data/atlas/` with the retrieval date and the query, so builds are reproducible offline.
5. Truth values come from the evidence-tier table (`epistemic_calibration.metta`) and the existing calibration rules,
   never typed by hand or by a model. A sign (Pos/Neg) needs a stated source. If a new evidence category is needed, add
   it to `epistemic_calibration.metta` with a comment justifying its number relative to the existing ones; flag it in
   your report. No confidence of exactly 1.0 on any link (lib_pln's Truth_Revision gives no result at c = 1).
6. No hidden heuristics in Python that decide the ranking. Python may assemble facts and call the engine; the order
   comes from PLN conclusions plus the one read-out rule below.
7. Keep tests fast and offline. Use `../pln_longevity/.venv/bin/python`. `.petta` is a symlink to the PeTTa checkouts.

## Input (what ALIS sends for one risk)

```json
{"disease": "Cardiovascular disease including congestive cardiac failure",
 "sex": "M",
 "pc_groups": ["PC1M", "PC5M"],
 "pc_contributions": {"PC1M": 2.1, "PC5M": 0.7},
 "risk_window": "early"}
```

`pc_groups` is ordered strongest first (as the ALIS backend lists `contributing_pcs`). `pc_contributions` and
`risk_window` are optional. The PC groups are those of Fong et al. 2025 (LinAge2, npj Aging 11:29, PMC12019333),
Supplementary Table 5: per sex, per PC, an early and a late risk window, with causes of death, associated diseases,
biological mechanisms and recommended interventions.

## Vocabulary (MeTTa symbols; CamelCase, no `-`, `<`, `>`)

| Kind | Form | Example |
|---|---|---|
| PC group | `PC<n><M/F>` | `PC1M` |
| Risk window | `EarlyWindow`, `LateWindow` | |
| Disease | CamelCase; reuse existing KB symbols where they exist | `CardiovascularDisease`, `CoronaryHeartDisease`, `CongestiveHeartFailure`, `Stroke` |
| Mechanism (LinAge2 category) | `Mech_<CamelCase>` | `Mech_VascularAging`, `Mech_Inflammation` |
| Pathway | `Pathway_<CamelCase>` | `Pathway_MTORSignaling` |
| Gene / protein target | `Gene_<HGNC symbol>` (existing convention) | `Gene_MTOR`, `Gene_HMGCR` |
| Compound | the KB's existing name when it has one (see `pln_chat/core/drugage_router.py:resolve_compounds`), else CamelCase of the INN | `Rapamycin`, `Atorvastatin` |
| Lifestyle intervention | `Lifestyle_<CamelCase>` | `Lifestyle_IncreaseExercise` |

## Facts (non-chaining; relevance and context)

```
(PCGroupWindow PC1M EarlyWindow)                          ; the row exists
(PCAssociatedDisease PC1M EarlyWindow CardiovascularDisease)
(PCMechanism PC1M EarlyWindow Mech_VascularAging)
(PCRecommends PC1M EarlyWindow Lifestyle_IncreaseExercise)
(MechanismPathway Mech_MetabolicAging Pathway_MTORSignaling MappingHigh)   ; MappingHigh | MappingMedium
(GeneInPathway Gene_MTOR Pathway_MTORSignaling)            ; membership only, no direction
(CandidateFor CardiovascularDisease Atorvastatin)           ; the candidate pool
(Approved Atorvastatin CardiovascularDisease)               ; FDA-labelled indication
```

Every fact file names its source in a header comment; every row-level fact derived from a table carries the source in
a sibling atom when the table has row ids.

## Chaining links (what PLN reads)

The existing canonical link: `(Effect <from> <to> <Pos|Neg> (stv s c))`. Pos = raises, Neg = lowers. Every Effect
atom the atlas adds sits on one line and has a sibling provenance atom on the next line:

```
(Effect Atorvastatin Gene_HMGCR Neg (stv 0.9 0.85))
(EffectSource Atorvastatin Gene_HMGCR ChEMBLMechanism "CHEMBL1487:INHIBITOR" MultipleHumanTrials)
```

`(EffectSource <from> <to> <SourceKind> "<reference>" <EvidenceCategory>)`; the confidence must equal
`(evidence-confidence <EvidenceCategory>)` or a documented calibration of it.

Allowed link kinds (route shape: compound -> target -> pathway -> mechanism -> disease, or a direct compound -> disease):

| From -> To | Sign source | Notes |
|---|---|---|
| Compound -> Gene | ChEMBL mechanism `action_type` (INHIBITOR, ANTAGONIST, BLOCKER, NEGATIVE MODULATOR -> Neg; AGONIST, ACTIVATOR, POSITIVE MODULATOR, OPENER -> Pos; anything else: no link) | |
| Gene -> Pathway | the gene's stated role in the pathway (UniProt function, Reactome, or a review); core activator -> Pos, inhibitor of the pathway -> Neg; unclear -> no Effect, keep `GeneInPathway` only | curate only target genes of candidate compounds |
| Pathway -> Mechanism | a cited review stating that more pathway activity worsens (Pos) or protects against (Neg) the ageing mechanism | |
| Mechanism -> Disease | `(PCAssociatedDisease ...)` alone is NOT a sign; a cited source for direction | most are Pos |
| Compound -> Disease | human evidence: FDA-labelled indication (Neg on the disease), human trials in `human_evidence.metta`, or snapshot PubMed RCT/meta-analysis findings with PMID | |
| Compound -> Lifespan / Mortality | the existing DrugAge lift and paper-level fold (`drugage_calibration.metta`, `pln_chat/ontology/drugage_fold.py`) | animal evidence; reaches Mortality, not the disease |

## Ranking (the one read-out rule)

For a request, the relevant mechanisms are the `PCMechanism` of the given PC groups in the given window (both windows
when none is given). A route counts for the request when it ends at the disease (or a subtype by `Inheritance`) and
either passes through a relevant mechanism or is a direct compound -> disease link. For each candidate, PLN derives the
routes; stamp-disjoint routes of the same sign are combined by lib_pln's `Truth_Revision` (routes sharing a link are
not independent and are not revised together; keep the best of them). That gives at most one Neg (protective) and one
Pos (harmful) conclusion per candidate. Rank score = `s_Neg * c_Neg - s_Pos * c_Pos` (the existing `rank-score`
convention: strength times confidence). Animal-only lifespan evidence is reported as its own block per candidate and
enters the score only through Mortality when the disease is a cause of death in the PC row; say so in the output.

## Output (`POST /atlas/rank`)

```json
{"disease": "...", "sex": "M", "pc_groups": [...], "relevant_mechanisms": [...],
 "items": [{"name": "Atorvastatin", "rank": 1, "score": 0.41,
            "protective": {"strength": 0.6, "confidence": 0.7}, "harmful": null,
            "routes": [{"nodes": ["Atorvastatin", "Gene_HMGCR", "..."], "sign": "Neg",
                        "strength": 0.5, "confidence": 0.6,
                        "evidence": [{"from": "...", "to": "...", "source": "ChEMBLMechanism",
                                      "reference": "...", "tier": "...", "file": "atlas_compounds_cvd.metta:123"}]}],
            "approved": true, "animal_lifespan": {...} | null,
            "evidence_kinds": ["approved", "human_trial", "drugage", "mechanistic"]}],
 "lifestyle": ["Lifestyle_IncreaseExercise", "..."],
 "engine": {"runtime": "petta", "chainer": "pln", "complete": true, "kb_version": "<sha256 of the stack>"},
 "not_scored": [{"name": "...", "reason": "..."}]}
```

`evidence_kinds` is what the atlas v2 baseline sorts on; the harness needs it. `not_scored` lists candidates in the
pool with no route, with the reason.

## Files and owners

| Workstream | Branch | Owns |
|---|---|---|
| A. LinAge2 PC layer and pathways | `atlas-pln-a` | `atlas_linage2_pc.metta`, `atlas_pathways.metta`, `data/atlas/pc_groups*.json`, `data/atlas/pathways*.json`, `scripts/atlas/build_pc_layer.py`, `tests/test_atlas_pc_layer.py` |
| B. CVD compound evidence | `atlas-pln-b` | `atlas_compounds_cvd.metta`, `data/atlas/compounds_cvd*.json`, `scripts/atlas/build_compounds.py`, `tests/test_atlas_compounds.py`; may add categories to `epistemic_calibration.metta` (flag it) |
| C. Ranker, stack and endpoint | `atlas-pln-c` | `pln_chat/core/atlas_ranker.py`, `atlas_ranking.metta`, the `ATLAS_STACK` entry in `pln_chat/core/pln_runner.py`, the `/atlas/rank` route in `pln_chat/api.py`, `tests/test_atlas_ranker.py`, `tests/fixtures/atlas/` |
| D. Blind comparison harness | `atlas-pln-d` | `scripts/atlas/eval/`, `docs/atlas_pln/eval/`, `tests/test_atlas_eval.py` |

C and D start before A and B exist: they build against a small fixture KB under `tests/fixtures/atlas/` that follows
this contract (C writes it first and commits it early; D may copy it). Integration (merging A-D into `atlas-pln`,
running the suites, running the comparison) is done by the coordinating session.
