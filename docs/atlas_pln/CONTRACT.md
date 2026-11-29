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
| Biomarker (added 2026-11-29, workstream F) | `Biomarker_<CamelCase>` | `Biomarker_LDLCholesterol`, `Biomarker_SystolicBloodPressure` |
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
(BiomarkerRelevance Biomarker_SystolicBloodPressure Hypertension)  ; the condition the biomarker defines (workstream F)
(EvidenceId Rosuvastatin Biomarker_LDLCholesterol "PMID:18997196") ; the study a link rests on (workstream F)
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
| Compound -> Disease | human evidence: FDA-labelled indication (Neg on the disease), human trials in `human_evidence.metta`, or snapshot PubMed RCT/meta-analysis findings with PMID | strength: see below |
| Compound -> Biomarker (2026-11-29) | a trial or a meta-analysis of trials stating that the drug lowers the biomarker (Neg); s = the hazard-ratio rule's floor 0.5, tier by design | `atlas_biomarkers_cvd.metta` |
| Biomarker -> Disease (2026-11-29) | human genetic causal evidence (Mendelian randomization) that a higher biomarker raises the disease (Pos); s = the hazard-ratio rule on the per-unit ratio, tier `MendelianRandomization` | never a pool of drug outcome trials, so it restates no candidate's trial |
| Compound -> Lifespan / Mortality | the existing DrugAge lift and paper-level fold (`drugage_calibration.metta`, `pln_chat/ontology/drugage_fold.py`) | animal evidence; reaches Mortality, not the disease, through the translation hop below |

**Compound -> Disease strength** (changed 2026-11-29, workstream E; coordinator's decision). A compound -> disease link
graded by a trial's PRIMARY-endpoint hazard ratio or relative risk (an approved drug's landmark outcome trial, which grades
its indication link, or a geroprotector's own trial link) takes s = x / (x + k) with x = |ln ratio|:
`(hr->strength-saturating ratio k)` in `evidence_calibration.metta`, the saturating form of the DrugAge lifespan rule. A
protective ratio gives Neg, a harmful one Pos; the sign carries the direction, s the size. k is the median x over the
approved drugs' grading outcome ratios in `data/atlas/compounds_cvd.json`, computed by `scripts/atlas/build_compounds.py`
and written into `atlas_compounds_cvd.metta` with its derivation (`OutcomeRatioHalfSaturation`; n, the median, the list),
so a median-effect drug gets s = 0.5, the floor kept by a link with no usable ratio (no trial, a null, secondary or
modified-ITT endpoint, a combination's ratio, an endpoint outside the disease, an observational cohort's confounded
ratio, kept in the snapshot as data): the floor reads "assume a typical proven
effect". Confidence is unchanged: an approved drug's indication link stays MultipleHumanTrials (the approval tier), a
geroprotector's trial link takes its design's tier. `effect->strength`'s buckets stay as they are for the stacks that pin
them (GrimAge, the hyperon goldens); the biomarker layer keeps its own rules.

**The animal -> human translation hop** (changed 2026-11-29, workstream C). Pooling many animal papers raises the
confidence in the ANIMAL fact; carrying it to human mortality is a separate, uncertain step. The ranker chains a
candidate's pooled DrugAge conclusion as `<candidate> -> AnimalLifespan`, then `AnimalLifespan -> Lifespan` (Pos, strength
1.0, confidence `(evidence-confidence AnimalStudies_Replicated)` = 0.65 when any of the candidate's DrugAge rows is in a
vertebrate by `species_taxonomy.metta`, else `(evidence-confidence AnimalStudies_Single)` = 0.50; `atlas-translation` in
`atlas_ranking.metta`), then the knowledge base's `Lifespan -> Mortality`. The chainer composes the hop with lib_pln's Modus
Ponens like any other link (so it also takes the per-hop discount). Each route's evidence names it (source
`AnimalToHumanTranslation`, file `atlas_ranking.metta:<line>`), as does the trace; `engine.translation` gives each
candidate's tier.

## The causal biomarker layer (added 2026-11-29, workstream F)

LinAge2's mechanism categories are too coarse to carry a cited direction from a drug target, so on the real data no route
passed a mechanism. `atlas_biomarkers_cvd.metta` (generated by `scripts/atlas/build_biomarkers.py` from
`data/atlas/biomarkers_cvd.json`; in `ATLAS_DATA_FILES` only) adds biomarker nodes between the candidates and the disease:

* `(Effect Biomarker_X <CardiovascularDisease or a subtype> Pos (stv s c))`: human genetic causal evidence (Mendelian
  randomization), never a pool of drug outcome trials (an RCT meta-analysis such as CTT pools the candidates' own outcome
  trials, so a route through it would restate them; those are recorded as `supporting` only). s = the hazard-ratio rule on
  the per-unit ratio; c = `(evidence-confidence MendelianRandomization)` = 0.75, a tier added for this layer
  (`epistemic_calibration.metta` justifies it between SingleHumanTrial 0.70 and MultipleHumanTrials 0.85). A link ends
  at the outcome the source measured (CoronaryHeartDisease for most), which counts for CardiovascularDisease by
  `Inheritance`.
* `(Effect <Compound> Biomarker_X Neg (stv 0.5 c))`: a trial or a meta-analysis of trials stating that the drug lowers the
  biomarker; s = the rule's floor (a biomarker change is not a ratio of risks; its size is in the reference), c = the
  design's tier. The source is the drug's own outcome trial when its abstract states the change, else the highest-tier
  source found.
* `(EvidenceId <from> <to> "<study id>")` on every link: the study it rests on (its primary publication's PMID; a secondary
  analysis carries its parent trial's id). A drug -> biomarker link from the drug's outcome trial also gives the
  compound -> disease link of `atlas_compounds_cvd.metta` the same id. When two links join the same pair, the id names
  the one whose EffectSource reference cites it; an id that names no link is a warning.
* `(BiomarkerRelevance Biomarker_X <condition>)` with `(BiomarkerRelevanceSource ...)` quoting the MeSH scope note that
  defines the condition by the biomarker: LDL -> Hypercholesterolemia and Hyperlipidemia, triglyceride-rich lipoproteins
  and lipoprotein(a) -> Hyperlipidemia, systolic blood pressure -> Hypertension, BMI -> Obesity, HbA1c ->
  DiabetesMellitus, IL-6 signalling (read out as hsCRP) -> Mech_Inflammation.

## Ranking (the one read-out rule)

For a request, the relevant mechanisms are the `PCMechanism` of the given PC groups in the given window (both windows
when none is given), and the relevant biomarkers (2026-11-29) those whose `BiomarkerRelevance` condition the same rows
list as a `PCAssociatedDisease` or a `PCMechanism` (`atlas-relevant-biomarker`). A route counts for the request when it
ends at the disease (or a subtype by `Inheritance`) and either passes through a relevant mechanism or a relevant
biomarker, or is a direct compound -> disease link. For each candidate, PLN derives the routes; routes of the same sign
with disjoint evidence units are combined by lib_pln's `Truth_Revision` (routes sharing a link are not independent and
are not revised together; keep the best of them). A route's evidence units (2026-11-29) are its links' evidence ids, the
links that rest on one study (`EvidenceId`) counting as one unit, so the same trial restated by two layers (a drug's
outcome-trial link and its biomarker link) is never revised as two pieces of evidence. The chainer's own ids stay one per
link (the library refuses a chain whose premises share one); units are used only in the revision. That gives at most one
Neg (protective) and one Pos (harmful) revised conclusion per candidate.

The value of a side (changed 2026-11-29, workstream C) is `max(s * c of its best single route, s * c of its revised
conclusion)` (`atlas-side-value`), and rank score = protective value - harmful value (`atlas-score`; a side with no route
is 0; strength times confidence is the existing `rank-score` convention). Why the max: `Truth_Revision` gives a
confidence-weighted mean of the strengths, so revising a strong route with a weaker independent one lowers `s * c`; with
the revised value alone, an extra weak harmful finding RAISED a candidate's score and an extra relevant protective route
lowered it. With the max, a side never falls below what its strongest route alone gives, so adding a weaker independent
route to a side never lowers it below that route. The guarantee is that bound, not full monotonicity: when two or more
routes have revised a side above its best route, a further route whose strength is below that revised `s * c` still
lowers the revision part, down to at most the best route. The output reports both numbers per side.

Human null outcome evidence (2026-11-29, workstream G). `(HumanNull <candidate> <the disease or a subtype> "<pmid>" <tier>)`
is a human outcome study that found no effect: evidence that the effect is near zero. It is a truth value on the protective
side, `(stv 0.0 (evidence-confidence <tier>))` (`atlas-null-truth`; a tier at confidence 1.0 is left out by name, like a
link under rule 5), and its evidence unit is its own PMID: shared only with the links that rest on the same study (an
`EvidenceId` naming it, or an EffectSource reference citing `PMID:<pmid>`; both ids compared with a leading `PMID:` and
whitespace stripped), so it is stamp-disjoint from every route not built on that trial. The protective side is read in two
steps: (a) the supportive value, `atlas-side-value` of the best route and the revision as above (`supportive_value`,
`supportive_read_out`); (b) each of those two conclusions is revised with every null it is stamp-disjoint from by lib_pln's
own `Truth_Revision` (`atlas-revise-nulls`, evaluated by the library), and the protective value is `atlas-side-value` of the
two results (`null_revision`). Strength 0.0 gives `s * c = s * w / (w + w_null + 1)` (w = c / (1 - c)) against the
conclusion's `s * w / (w + 1)`, so a null only lowers the protective side. Why both conclusions and not only the one the
supportive value read out: a new best route of high strength and low confidence (s 1.0, c 0.6) over a route of s 0.55,
c 0.95 raises the supportive value from 0.5225 to 0.6, but revised with a MultipleHumanTrials null it alone gives 0.184
against the old route's 0.407, so revising only the read-out would let more supportive evidence lower the side; the max over
both gives 0.440 (the revision of the two). The guarantee is the same kind of bound as the side's: the protective value is
never below its best route revised with the nulls and never above the supportive value, and a route stamp-disjoint from
those taken whose strength is at least the protective value never lowers it.

The rules for a null that shares a study with a route: a DIRECT outcome link on the same trial (the trial reported both) is
not revised against it, as for any shared unit; a protective SURROGATE route (one passing through a `Biomarker_` node)
resting on the null's study is DROPPED before the read-out, because that study measured the outcome directly and found no
effect, which supersedes the surrogate inference (e.g. Metformin -> HbA1c -> CHD on UKPDS 34, the bulk of the null
meta-analysis PMID 28770324). Dropped routes are listed per item (`dropped_routes`, with the reason); a candidate whose only
counted routes were dropped is in `not_scored` with them. Nulls never touch the harmful side: harm (Pos on the disease) stays
its own side, unchanged.

Animal-only lifespan evidence is reported as its own block per candidate and enters the score only through Mortality when
the disease is a cause of death in the PC row; say so in the output.

The pool is `CandidateFor` of the disease and its subtypes, never a parent's. A disease the atlas knows (a PC row names it,
or a label maps to it) with no pool is refused with 422 `no_candidate_pool`, naming the diseases that have one; an empty
ranking marked complete would read as "nothing helps".

Rule 5 at read time: a link with confidence 1.0 (other than the knowledge base's definitional `Lifespan -> Mortality`
bridge) is left out of the ranking, named with its file:line and atom in `engine.warnings` and in `engine.skipped`
(reason `ConfidenceOne`); the rest is ranked. A link whose confidence differs from its EffectSource's tier is ranked and
warned (`engine.warnings`), since a documented calibration (c = k x tier) is allowed.

## Output (`POST /atlas/rank`)

```json
{"disease": "...", "sex": "M", "pc_groups": [...], "relevant_mechanisms": [...], "relevant_biomarkers": [...],
 "items": [{"name": "Atorvastatin", "rank": 1, "section": "treatment", "section_rank": 1, "score": 0.42,
            "protective": {"strength": 0.6, "confidence": 0.7, "value": 0.42, "read_out": "best_route",
                           "best_route": {"strength": 0.6, "confidence": 0.7, "value": 0.42, "nodes": ["..."]},
                           "revision": {"strength": 0.55, "confidence": 0.75, "value": 0.4125, "routes": 2}},
            "harmful": null,
            "routes": [{"nodes": ["Atorvastatin", "Gene_HMGCR", "..."], "sign": "Neg",
                        "strength": 0.5, "confidence": 0.6, "kind": "mechanistic", "stamp": [3, 9], "units": [3, 9],
                        "evidence": [{"from": "...", "to": "...", "source": "ChEMBLMechanism",
                                      "reference": "...", "tier": "...", "file": "atlas_compounds_cvd.metta:123"}]}],
            "approved": true, "animal_lifespan": {...} | null,
            "human_nulls": [{"pmid": "28917545", "disease": "CardiovascularDisease", "tier": "SingleHumanTrial",
                             "strength": 0.0, "confidence": 0.7, "units": [255], "same_study": [], "applied": true}],
            "dropped_routes": [{"nodes": ["..."], "null": "28770324", "reason": "surrogate route superseded by ..."}],
            "evidence_kinds": ["approved", "human_trial", "drugage", "mechanistic"],
            "display_name": "Atorvastatin",
            "explanation": {"summary": "Atorvastatin ranks 1st among treatments (score 0.42 = ...); ...",
                            "bullets": ["Approved for cardiovascular disease (ChEMBL phase-4 indication). ...", "..."],
                            "sources": [{"pmid": "12686036", "trial": "ASCOT-LLA"}]}}],
 "relevance": {"mechanisms": [...], "biomarkers": [...], "cause_of_death": [...]},
 "lifestyle": ["Lifestyle_IncreaseExercise", "..."],
 "engine": {"runtime": "petta", "chainer": "pln", "complete": true, "kb_version": "<sha256 of the stack>",
            "drugage_source": "drugage_etl.metta", "drugage_path": "build/drugage_etl.metta", "drugage_rows": 477,
            "translation": {"Rapamycin": "AnimalStudies_Replicated"},
            "shared_evidence": [{"study": "PMID:18997196", "links": ["Rosuvastatin -> Biomarker_LDLCholesterol", "..."]}]},
 "not_scored": [{"name": "...", "reason": "...", "display_name": "...", "explanation": "<the reason in plain words>"}]}
```

Each side (`protective`, `harmful`) carries `value` (what the score reads), `read_out` (`best_route` or `revision`, the
one the value comes from), and both numbers: `best_route` and `revision`; `strength` and `confidence` are those of the
one read out, so `value = strength * confidence`. The protective side also carries `supportive_value` /
`supportive_read_out` (before nulls; `best_route` and `revision` are before nulls too) and `null_revision` (null when no null
was revised in, else `{"best_route": {...}, "revision": {...}}`, each with the PMIDs revised in); `value` and `read_out` are
then those after the nulls.

`display_name` and `explanation` (added 2026-11-29, per item; additive). `display_name` is the KB's `DisplayName` atom
(`Colchine` -> "Colchicine"), else the symbol. `explanation` is `{"summary": str, "bullets": [2-5 str], "sources":
[{"pmid", "trial"}]}`, built by `pln_chat/core/atlas_explain.py` deterministically from the item's own output fields and the
response's `pc_groups` and `relevance`: no LLM, no lookup, no claim beyond the evidence. Each bullet names its evidence
(trial name and PMID, design, the effect where the EffectSource reference holds it, e.g. "JUPITER (PMID 18997196), a
randomized trial, showed hazard ratio 0.56 (0.46-0.69) vs placebo"); it states what lowered the score (an applied human
null with the protective value before and after, a harmful finding, a dropped surrogate route), why the animal lifespan
evidence counted or not (the cause-of-death row, the translation tier), and which PC row's condition made a biomarker or
mechanism route relevant. A randomized design "showed"; a Mendelian randomization, observational, animal or mechanistic
source "suggests"; never "proven" or "recommended". Every PMID or trial the text names is in that item's evidence,
`human_nulls` or `dropped_routes` (`tests/test_atlas_explain.py` checks it over the real KB). The explanation is descriptive:
the score never reads it. Each `not_scored` entry also carries `display_name` and `explanation` (its reason in plain
words). The response carries `relevance` (added 2026-11-29): `mechanisms` [{mechanism, pc_group, window}], `biomarkers`
[{biomarker, condition, pc_group, window, via}] (via = PCAssociatedDisease or PCMechanism) and `cause_of_death` [{disease,
pc_group, window}], the rows the relevance and the animal read-out used.

`section` (added 2026-11-29) is `treatment` when `(Approved <candidate> <the disease or a subtype>)` holds, else
`investigational`, like ALIS's two lists; `section_rank` is the rank within the section by the same score; `rank` stays
the global one.

`evidence_kinds` is what the atlas v2 baseline sorts on; the harness needs it. It is descriptive (the score never reads
it) and sign-aware (2026-11-29): `approved`; `human_trial` / `human_trial_harm` (a direct compound -> disease link at a
human-trial tier, RCT_Human, MultipleHumanTrials or SingleHumanTrial, that is not an FDA label); `human_null` (a
`HumanNull` on the disease or a subtype); `human_cohort` /
`human_cohort_harm` (a direct link at an observational tier, Epidemiological); `drugage` / `drugage_harm` (the animal
lifespan conclusion); `mechanistic` / `mechanistic_harm` (a counted route through a relevant mechanism). A `_harm` kind
is Pos (harmful) evidence; the plain kind is Neg (protective). Order: approved, human_trial, human_trial_harm, human_null,
human_cohort, human_cohort_harm, drugage, drugage_harm, mechanistic, mechanistic_harm, biomarker, biomarker_harm (2026-11-29: a counted
route through a relevant biomarker; a route's `kind` is `direct`, `mechanistic`, `biomarker` or `animal_lifespan`, and an
evidence entry carries `study` when an `EvidenceId` names its link).

`engine.drugage_source` (file name), `engine.drugage_path` (path, repository-relative when inside it) and
`engine.drugage_rows` (rows of the pool's compounds in the slice) say which DrugAge rows were read; the harness uses them
to read the same rows. The service reads `build/drugage_etl.metta` (git-ignored, written by `bash scripts/run_etl.sh`);
when it is missing the request fails with 503 `atlas_kb_missing` naming that command. The committed 41-compound sample
is used only when a caller passes it explicitly.

`not_scored` lists candidates in the pool with no counted route (or whose derivation was refused or failed), with the
reason. With `require_complete: false`, a candidate whose derivation was `partial` stays in `items`, scored from the
routes it derived, with `complete: false`.

## Files and owners

| Workstream | Branch | Owns |
|---|---|---|
| A. LinAge2 PC layer and pathways | `atlas-pln-a` | `atlas_linage2_pc.metta`, `atlas_pathways.metta`, `data/atlas/pc_groups*.json`, `data/atlas/pathways*.json`, `scripts/atlas/build_pc_layer.py`, `tests/test_atlas_pc_layer.py` |
| B. CVD compound evidence | `atlas-pln-b` | `atlas_compounds_cvd.metta`, `data/atlas/compounds_cvd*.json`, `scripts/atlas/build_compounds.py`, `tests/test_atlas_compounds.py`; may add categories to `epistemic_calibration.metta` (flag it) |
| C. Ranker, stack and endpoint | `atlas-pln-c` | `pln_chat/core/atlas_ranker.py`, `atlas_ranking.metta`, the `ATLAS_STACK` entry in `pln_chat/core/pln_runner.py`, the `/atlas/rank` route in `pln_chat/api.py`, `tests/test_atlas_ranker.py`, `tests/fixtures/atlas/`; the explanations and the UI tab (2026-11-29): `pln_chat/core/atlas_explain.py`, `pln_chat/atlas_tab.py`, `tests/test_atlas_explain.py` |
| F. Causal biomarker layer (2026-11-29) | `atlas-pln-c` | `atlas_biomarkers_cvd.metta`, `data/atlas/biomarkers_cvd.json`, `scripts/atlas/build_biomarkers.py`, `tests/test_atlas_biomarkers.py`, the `MendelianRandomization` tier |
| D. Blind comparison harness | `atlas-pln-d` | `scripts/atlas/eval/`, `docs/atlas_pln/eval/`, `tests/test_atlas_eval.py` |

C and D start before A and B exist: they build against a small fixture KB under `tests/fixtures/atlas/` that follows
this contract (C writes it first and commits it early; D may copy it). Integration (merging A-D into `atlas-pln`,
running the suites, running the comparison) is done by the coordinating session.
