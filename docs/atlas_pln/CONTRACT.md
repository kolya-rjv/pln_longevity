# Atlas PLN ranker: the shared contract

Written 2026-11-28. Branch `atlas-pln` (work tree `../pln_longevity_atlas`), cut from `pln-reasoning-trace` 72de462.
Four workstreams build against this file in parallel, each on its own branch cut from `atlas-pln`. If a workstream must
change the contract, it says so in its report; it does not silently diverge.

## Goal

ALIS's Intervention Atlas (rejuve-bio/chatbot-ALIS, `app/services/atlas_v2.py`) ranks interventions for one risk area
with a fixed sort key. We build the piece the ALIS proposal calls "PLN scores every recommendation, with a trace":
a service that takes what the ALIS backend already sends for one risk, and returns candidate interventions ranked by
PLN truth values, each with the routes and evidence behind it. Plus a harness that compares it, blind, against the
atlas v2 ordering on the same candidate pool. Scope at first: **one risk area, cardiovascular disease**, both sexes.
Since 2026-12-05 (see "Risk areas" and "Audit mode" below): **every LinAge2 risk area of the ALIS risk list**, and an
audit mode that scores the candidates ALIS's own atlas proposes, by free-text name. Since 2026-12-06 ("Layers of the other
risk areas"): the mechanism and causal biomarker layers, which the cardiovascular root alone had, for the other 35 areas.

Not ours, do not build: the clinician feedback loop (Kedist's `feedback-loop` branch of chatbot-ALIS already has it),
the atlas UI, the LLM summary, LIST-level safety checks (ALIS's atlas has them). Since 2026-12-06 patient-specific safety
reasoning is ours, and the split with ALIS is written down: see "Patient safety".

## Hard rules (every workstream)

1. Never touch `../pln_longevity` (branch linage2), `../pln_longevity_petta`, other work trees, or `main`. Never push.
   Commit only on your own branch, messages ending with `Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>`.
2. All application routes run on PeTTa with the full application KB. Tests and backtests can supply an isolated
   snapshot so a hidden study cannot re-enter a ranking. Each claim is loaded once. Multiple source records
   remain traceable for revision and hold-out.
3. Atlas uses the PLN chainer without changing the chainer settings of other routes.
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
`risk_window` are optional. Optional too (2026-12-05): `candidates`, a list of free-text compound names, and `audit`
(see "Audit mode"); and (2026-12-11) `tv_policy` and `tv_k`, which value the same routes under another set of truth-value
rules beside the default (see "Truth-value policies"). `disease` is any risk name of the ALIS list (`DiseaseLabel` atoms; compared the way ALIS normalises a
risk name: lower case, punctuation ignored) or a KB disease symbol. The PC groups are those of Fong et al. 2025 (LinAge2, npj Aging 11:29, PMC12019333),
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
| Biomarker (added 2026-11-29, workstream F) | `Biomarker_<CamelCase>` | `Biomarker_LDLCholesterol`, `Biomarker_SystolicBloodPressure`, `Biomarker_BoneMineralDensity` (2026-12-06) |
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
| Compound -> Biomarker (2026-11-29) | a trial or a meta-analysis of trials stating that the drug lowers the biomarker (Neg) or, since 2026-12-06, raises it (Pos: bone mineral density); s = the hazard-ratio rule's floor 0.5, tier by design | `atlas_biomarkers_cvd.metta`, `atlas_layers_risks.metta` |
| Biomarker -> Disease (2026-11-29) | human genetic causal evidence (Mendelian randomization) that a higher biomarker raises the disease (Pos) or, since 2026-12-06, lowers it (Neg: bone mineral density and fracture); s = the hazard-ratio rule's floor 0.5 (direction only, the coordinator's decision of 2026-11-29; the per-unit estimate is kept as data), tier `MendelianRandomization` | never a pool of drug outcome trials, so it restates no candidate's trial |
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

## Risk areas (added 2026-12-05)

`data/atlas/risk_areas.json` is the table of risk areas: 36 KB disease symbols (every disease a PC row associates or lists
as a cause of death), each with the names ALIS sends for it (`DiseaseLabel` atoms), its MeSH root descriptors (ALIS's own
`app/services/disease_terms.py` at the recorded commit, read as data; each deviation is noted in the entry) and its
descriptor set: the roots and every descriptor under them in the MeSH tree, minus excluded subtrees (pulmonary and
pregnancy-induced hypertension are not Hypertension). `atlas_compounds_risks.metta` (generated by
`scripts/atlas/build_risk_pools.py` from that table, `compounds_risks.json` and `outcomes_risks.json`; in
`ATLAS_DATA_FILES`) holds the pools and compound evidence of the 35 areas besides the cardiovascular root, whose file is
unchanged. The rules are those of the cardiovascular build, in one module both the builder and the audit path call
(`pln_chat/core/atlas_evidence.py`); one k (`OutcomeRatioHalfSaturation`, the cardiovascular file's) for every area.

* **Pool** of an area: (a) every molecule ChEMBL files at phase 4 for a descriptor of the set that the approval rule
  confirms, that is not withdrawn and is a treatment (ChEMBL's therapeutic flag; no diagnostic ATC or FDA class); (b) the
  cardiovascular build's geroprotector part (the same DrugAge / ITP compounds are candidates everywhere); (c) a compound
  with a curated human outcome record for the area. A ChEMBL phase-4 molecule the rule does not confirm is kept as
  `(CandidateExcluded <D> <C> "<why>")`, never silently dropped.
* **Approved** (stricter than the hand-picked cardiovascular pool, because here the pool is automatic): ChEMBL phase 4 in
  the area's descriptor set AND a second structured source: NLM MED-RT (`may_treat` / `may_prevent` a descriptor of the
  set), or the INDICATIONS section of the drug's FDA label naming a MeSH term of the set. The sources are written in the
  EffectSource reference of the indication link (the ChEMBL id and descriptors, then the MED-RT relation, or the label's
  set id and the sentence that names the condition); `ApprovedSource` is written only for a curated label approval. ChEMBL alone is not taken: its label text mining also files a disease named in a warning (celecoxib
  for stroke). A curated FDA-label record is the third way in (raloxifene's breast-cancer risk reduction for Cancer).
  Limit: a label can name the condition it treats a complication of (dantrolene for spasticity after stroke, which MED-RT
  files under cerebral infarction too); such a drug is Approved at the floor, and its reference shows the source.
* **Compound -> Disease**: one Neg link per approval at the approval tier; strength the floor 0.5 unless an outcome record
  grades it. A record grades a link only at the disease node its trial's population and primary endpoint belong to
  (stroke for Stroke, incident diabetes for DiabetesMellitus, fracture for the fracture areas, kidney failure or
  progression for ChronicKidneyDisease, exacerbations for the lung areas). Records: `data/atlas/outcomes_risks.json`
  (44, each with the abstract sentence that states the ratio; `build_risk_pools.py verify` re-reads every PMID from PubMed
  and checks the sentence is there verbatim and the ratio and interval are in it; the result is stored per record). A
  null is a `HumanNull` (it revises the protective side down, as in the cardiovascular build); a harm is a Pos link; a
  secondary endpoint, a combination arm or a cohort gives direction only (the floor).
* **Areas with no ratio evidence**: the approved drugs of Hypertension, Hypercholesterolemia / Hyperlipidemia, Obesity,
  Anemia, Thyroid disease, Arthritis, Chronic liver disease, Visual impairment, Pneumonia and the small diabetic
  complication areas are tested on a measurement or a response criterion, not on a ratio of disease events, so their links
  keep the floor and the approved drugs tie. That is what the evidence in the knowledge base says, not a ranking.
* **Evidence units**: every approval link of one compound carries the same `EvidenceId` (`<ChEMBL id>:phase4`, or the FDA
  set id), written in its own EffectSource reference; a graded link also carries its study id. A disease and its subtypes
  therefore count one approval once, and the cardiovascular root's links get the same ids from this file.
* **Cardiovascular subtypes**: a landmark record of the cardiovascular build grades a compound's link at the subtype its
  trial's population has (DAPA-HF at CongestiveHeartFailure); at its other approved subtypes the link keeps the floor,
  bounded from above by that record (`indication_ceiling`: an assumed typical effect never outranks the compound's own
  measured effect). A root request keeps every score the cardiovascular build gave its 57 candidates
  (`tests/test_atlas_risk_pools.py`); it gains the subtype-approved drugs the hand-picked pool did not hold.
* **Memory**: PeTTa's peak memory at load grows in steps with the text it parses, and provenance strings were most of the
  atlas files' text. The engine never matches a provenance fact (`EffectSource`, `ApprovedSource`, `CandidateReason`,
  `CandidateExcluded`, `MechanismNotLinked`, `CandidateUnlinked`, `GeneInPathwaySource`: Python reads them from the file
  text), so the ranker loads the stack with those lines left empty (`atlas_ranker.engine_text`; line numbers, `kb_version`
  and every reported file:line are of the full files). Measured on the development Mac: a cardiovascular request's PeTTa
  child peaks at 191 MB with all 36 areas loaded (181 MB before them; the limit is 512 MB). The generated file is kept
  lean for the same reason (a candidate's reason is written only where no other fact states it). Loading every root
  `.metta` file raw into one child now peaks at about 340 MB (117 MB before); no route does that, and
  `tests/test_petta_sandbox.py::test_real_workloads_fit_in_far_less_than_the_default_limit` was changed to check the
  curated files and the atlas stack as loaded, each under half the limit, and the whole root under the limit.
* **The mechanism and biomarker layers of these areas** were not part of this build; they came on 2026-12-06 ("Layers of
  the other risk areas", next section). Until then the counted routes outside the cardiovascular root were direct links
  and (where the disease is a cause of death in the PC row) animal lifespan evidence, so 26 of the 35 areas gave one
  answer whatever PC group a request named.

## Layers of the other risk areas (added 2026-12-06)

The cardiovascular root had two layers between a candidate and the disease; the other 35 areas now have them too, by the
same rules. Without them a patient's PC groups changed a non-cardiovascular ranking only by deciding whether the disease is
a cause of death. `atlas_layers_risks.metta` (generated by `scripts/atlas/build_risk_layers.py` from
`data/atlas/layers_risks.json`; in `ATLAS_DATA_FILES`, after the compound files) holds the gene -> pathway roles and the
biomarker links; the mechanism -> disease links are in `atlas_pathways.metta` (`data/atlas/pathways.json`, records with
`added`). Fracture has no PC row, so no request reaches it; its one link is there for a request by symbol.

* **Sourcing.** PubMed through the session's PubMed MCP tools, by four sourcing agents and the coordinating session; every
  proposal was then read by the coordinating session, which refused 17 of 49 proposed mechanism links and 8 of 31 proposed
  biomarker links. Every kept record carries one contiguous abstract quote of at most 40 words; `build_risk_layers.py
  verify` re-reads each PMID from PubMed (NCBI efetch) and stores whether the quote is in the record and whether the
  numbers of the record's effect are written in the quote; `render` and `build_pc_layer.py` refuse an unverified record.
  92 PubMed records carry the 165 links. Gene data: Open Targets (Reactome pathways and GO ids of the 189 target genes),
  Reactome release 98 (ancestors), UniProt (FUNCTION text). Nobody with clinical training has read the links.
* **Mechanism -> Disease** (32 signed, plus Pathway_OxidativeStress -> Mech_SmokingRelated and Pathway_Apoptosis ->
  Mech_CancerRelated; 139 pairs refused). Every pair of a mechanism and a risk area that one PC row lists together (as an
  associated disease or a cause of death) has a decision. A node means what the cardiovascular build made it mean:
  vascular aging = arterial stiffness (pulse wave velocity predicting incident disease), inflammation = chronic
  low-grade systemic inflammation, metabolic aging = the metabolic-syndrome axis, the smoking nodes = smoking's vascular
  and non-vascular damage. Tiers by the kind of source, with one addition: a single prospective cohort (`CohortStudy`)
  is Epidemiological. The strength rule is fed only by a hazard ratio or relative risk per unit of the exposure; an
  odds ratio is recorded and keeps the floor. Refused, with the reason in the snapshot: a definitional pair (a category
  named for the disease; arthritis and bronchitis are inflammation by name; the metabolic syndrome contains obesity,
  hypertension, dyslipidaemia and raised glucose), a reverse arrow, a confounded association, a marker that is not a
  cause, and a link that a RANDOMIZED TRIAL OF THE MECHANISM contradicts: inflammation -> diabetes and -> hypertension
  (canakinumab lowered hsCRP and IL-6 and prevented neither, CANTOS), inflammation -> heart failure (infliximab did not
  improve it and worsened it at high dose, ATTACH). That last rule is the 2026-11-29 surrogate lesson applied to a
  mechanism node: the cardiovascular link of Mech_Inflammation rests on CANTOS, so CANTOS's nulls bound it.
* **Gene -> Pathway** (7 signed roles: TNF, TLR7 and TLR9 into NF-kB signaling; TLR7, TLR9 and C5 into innate immune
  activation; P2RY12 into platelet aggregation). A sign only where the gene's UniProt FUNCTION text states its role in the
  pathway's process (quoted; the builder checks the quote against the snapshot's text), never from membership, never into
  the three membership-only pathways. 15 recorded decisions NOT to sign say why (neprilysin and amyloid clearance, the
  glucocorticoid receptor and neuroinflammation, thrombin and platelet aggregation, the VEGF axis and endothelial
  function). One addition to the membership rule, in this file only: where a pathway's ALIS Reactome id does not hold a
  gene, one of its ALIS GO ids does (the cardiovascular builder reads GO only when the mapping has no Reactome id, which
  leaves P2RY12 out of platelet aggregation). So the mechanisms a candidate can reach today are Mech_Inflammation (TNF
  inhibitors, hydroxychloroquine, the C5 inhibitor) and Mech_VascularAgingSmokingRelated (the P2Y12 antagonists); the
  links out of the other mechanisms are documented and wait for a signed gene.
* **Biomarker -> Disease** (23 links, Mendelian randomization only, the floor strength). The exposure must be the
  biomarker itself: a liability to type 2 diabetes is not HbA1c, and a pair with only that is not linked (the glycaemia
  links rest on glucose instruments, stated in each reference). A pair whose estimate is null, inconsistent across
  studies, only "nominally" significant, or gone in a multivariable analysis is in `not_linked` with its PMIDs. Two
  proposals were refused on trial evidence: systolic pressure -> diabetes (pressure lowering lowers new-onset diabetes
  overall, but beta blockers and thiazides raise it: a link would credit every antihypertensive) and LDL cholesterol ->
  diabetes (an inverse effect, kept as data: as a link it would make every LDL-lowering compound harmful for diabetes).
  One new node, `Biomarker_BoneMineralDensity`, relevant to a row that lists Osteoporosis (the MeSH scope note defines the
  condition by bone mass): a HIGHER value protects, so its disease links are Neg and its drug links Pos. Every pair of a
  biomarker and a risk area has a decision in the snapshot (`python scripts/atlas/build_risk_layers.py coverage`).
* **Drug -> Biomarker** (108 links from 54 records). Randomized evidence only. A class estimate goes to the class's
  members by a rule the snapshot states and freezes: the compounds the knowledge base links to the class's target gene
  with the class's sign (or, for a class with no single target gene, files under its ATC subgroup), that it holds as
  Approved for the condition the class's trials treat, minus the abstract's own exceptions (alogliptin, albiglutide for
  weight, dulaglutide for pressure). A compound's own record wins over its class's. A link from a secondary report
  carries its parent trial's study id (liraglutide's 56-week weight report and the 3-year diabetes report that grades
  its indication are one piece of evidence).
* **What a measured outcome does to a surrogate route.** Semaglutide lowers HbA1c and glycaemia raises diabetic
  retinopathy; SUSTAIN-6 measured retinopathy complications and found more (hazard ratio 1.76). That result is an
  outcome record of `outcomes_risks.json` (a harm on a secondary endpoint: its own Pos link at the floor), so the item's
  score is negative. Metformin's weight effect was sourced, verified and NOT linked: its cardiovascular null is filed
  at the root, which a subtype request does not see, so the link gave it an unopposed route to heart failure. The class
  estimates give DPP-4 inhibitors, sulfonylureas, meglitinides and lixisenatide an HbA1c link, and through glycaemia ->
  coronary disease a surrogate route, although the cardiovascular outcome trials of several were neutral. Five of those
  trials are therefore `HumanNull` records at the cardiovascular root (TECOS sitagliptin, SAVOR-TIMI 53 saxagliptin,
  CARMELINA linagliptin, ELIXA lixisenatide, ORIGIN insulin glargine; `outcomes_risks.json` now holds 50 records): at
  the root the null halves the route (0.143 to 0.072), and insulin glargine, which has no biomarker link, is listed as
  not scored with its null named. `build_risk_pools.py` files such a study at the root only for a compound the
  cardiovascular file does not hold; the compound joins the root's pool (five additions) with the study as its reason
  and gets no approval there. **Known limits**: EXAMINE (alogliptin) states only a one-sided bound in its abstract and
  is not recorded, so alogliptin's route has no null against it; no outcome trial is recorded for the sulfonylureas
  and meglitinides; and a null filed at the root is not seen by a request for a cardiovascular subtype (a
  coronary-disease audit still gives sitagliptin 0.143), which is how the read-out has always treated a parent's null
  and is pinned by `tests/test_atlas_risk_layers.py` so that a decision about it shows as a change of that test.
* **What the layers change, and what they cannot.** A two-link biomarker route is worth s * c = 0.25 x 0.47 to 0.57 =
  0.12 to 0.14, a four-link mechanistic route about 0.02; an approval's floor is 0.425, and the read-out rule (the max of
  a side's best route and its revision) never lets a weaker route lower a side. So the PC groups do not reorder an
  area's APPROVED drugs, by the rule; they decide which compounds with no evidence of their own for the area are scored
  (the geroprotector part of a pool, and whatever an audit request names), and in what order. One documented exception:
  when two or more routes had revised a side above its best route, a further weaker route lowers the revision back to
  the best route (metolazone at the cardiovascular root, 0.429 to 0.425, where the row lists hypertension).
  `scripts/atlas/pc_sensitivity.py` measures it: one request per PC row that lists an area (339), every pair of two
  different PC groups of one sex; `docs/atlas_pln/pc_sensitivity/REPORT.md` has the table before and after, and
  `REPORT_AUDIT.md` the same for audit requests that name every compound of the knowledge base (382), which is the
  question ALIS's bridge asks. Measured: of the 30 areas with a comparable pair of rows, 24 gave ONE answer whatever the
  PC group before; 19 do after for pool requests (opened: congestive heart failure, hypertension, diabetic peripheral
  neuropathy, chronic liver disease, arthritis), 17 for audit requests (also cognitive impairment and anaemia, through
  the inflammation route). In audit requests the mean Kendall tau-b between two PC groups falls from 0.86 to 0.72 for
  stroke and from 0.85 to 0.73 for chronic kidney disease. The 17 areas that still give one answer are those with no
  biomarker link found (lipids, obesity, thyroid, Alzheimer's disease, pneumonia, emphysema and bronchitis, visual
  impairment, falls, angina, diabetic foot ulcer, osteoporosis, spine fracture), or whose rows never list the condition
  the biomarker defines (myocardial infarction, diabetic retinopathy), or whose two comparable PC groups both list it
  (asthma: both list obesity), or where every compound with the route is approved and its own link outweighs it (hip
  fracture). The relevance rule is the limit for the second kind: a diabetic-retinopathy row does not list diabetes
  mellitus, so glycaemia is never relevant to it. Changing that is a change of the read-out rule.
* **The cardiovascular root.** The 58 candidates of the cardiovascular file keep their scores to 1e-9 in all 27
  single-row requests; the root's list gains the five compounds whose neutral outcome trials are recorded (above). Two tests of that build changed their assertion because a per-area link ends at a cardiovascular
  subtype (LDL and glycaemia -> myocardial infarction): a statin now has two LDL routes, and metformin's dropped surrogate
  routes are two (`tests/test_atlas_biomarkers.py`).
* **Explanations.** `core/atlas_explain.py` words a biomarker route by its two links' signs ("raises bone mineral
  density", "higher bone mineral density lowers the risk of ..."); a missing sign reads as before.
* **Memory.** The new file's engine text is 27 KB (its provenance lines are not loaded); the refusals of the other areas
  are counted, not listed, in `atlas_pathways.metta`. Measured on the development Mac: the atlas stack as a request loads
  it peaks at 110 MB with the new file and without it; every root `.metta` but the generated pools in one child 185 MB,
  the whole root 335 MB (limit 512 MB; `tests/test_petta_sandbox.py` checks all three). In the container
  `deploy/linux_memory_test.sh` passes and a ranking answers in about one second.

## Audit mode (added 2026-12-05)

ALIS's atlas proposes candidates by free-text name. `candidates` is free text in both modes: each name is normalised to
a KB symbol by tables (`pln_chat/core/atlas_names.py`, `data/atlas/compound_names.json`: KB symbols, ChEMBL preferred
names, synonyms, salt and other forms, ChEMBL ids, the KB's display names, DrugAge names; a trailing salt word is
dropped; no fuzzy match; a name two compounds carry is ambiguous and not resolved).

* Without `audit`: `candidates` restricts the area's pool, as before; `candidate_resolution` reports what each name
  resolved to; a name outside the pool or unresolved is in `not_scored`. Nothing is looked up.
* With `audit: true` every candidate gets a verdict (`audit.candidates`, one per input name):
  * `origin: curated`: the area's pool holds it; scored from the curated evidence.
  * `origin: kb`: a recorded compound outside this area's pool; scored from what the knowledge base holds (usually
    nothing countable for this area).
  * `origin: on_the_fly`: the knowledge base has no record of it. Its evidence is built at request time
    (`core/atlas_audit.py`, `core/atlas_sources.py`) from ChEMBL (molecule, forms, mechanism of action, indications),
    UniProt (gene names), NLM MED-RT and the FDA label (the approval's second source) and its DrugAge rows, by the same
    rule module, and loaded as one more block of this request's knowledge base (`atlas_audit_evidence`). The read-out rule
    is the same one; a test pins that an on-the-fly candidate and a curated one with the same facts get the same score.
  * `status`: `scored`, `no_evidence_in_kb` (with the reason: the name is unknown to every source, or the compound has
    nothing the rule can count for this area), or `derivation_failed`.
* **Registered trials are reported, never scored.** ClinicalTrials.gov's structured results give a primary-outcome ratio
  with its interval, but the registry indexes a trial by its POPULATION's condition, not by what the outcome measures (a
  cardiovascular-safety trial of a diabetes drug is filed under diabetes), and does not record which direction is
  benefit. So `lookup.registered_trials` lists them for a curator; a ratio enters the score only as a hand-verified
  outcome record. On-the-fly positive evidence is therefore an approval at the floor, a mechanism route, or animal
  lifespan evidence: nothing an automatic step could have misread.
* Open Targets is not queried at request time: in the cardiovascular build it supplies pathway MEMBERSHIP, which carries
  no sign and so no route; a signed gene -> pathway role is curated, and a looked-up compound whose target gene already
  has one in the knowledge base gets that route through its ChEMBL mechanism link.
* A risk area with no curated pool can be audited (no 422 `no_candidate_pool` in audit mode).
* Server settings: `ATLAS_AUDIT_LOOKUP` (`online` default, `cache`, `off`), `ATLAS_AUDIT_CACHE_DIR`, `ATLAS_AUDIT_BUDGET_S`
  (20), `ATLAS_AUDIT_MAX_LOOKUPS` (30). Lookups go only to a fixed list of public hosts over https, the caller's text only
  ever in a query parameter; every answer is kept with its query and retrieval date. No paid API, no key, no model.
* `engine.kb_version` covers the audit block too (it differs per audit request); `engine.curated_kb_version` is the
  hash without it.

## Patient safety (added 2026-12-06)

### Who does what (the split with ALIS)

Read in chatbot-ALIS (main 190d81d, 2026-12-01): `app/services/atlas_v2.py` drops a candidate that NLM MED-RT lists as
contraindicated with the RISK AREA'S OWN disease (`rxclass_service.get_contraindicated_drugs`, `ci_with` the area's MeSH
ids), drops withdrawn or unmarketed drugs (`openfda_service.is_marketed`), and shows the title of the FDA boxed warning
(`openfda_service.boxed_warning_title`). `safety_check.py` (web search + LLM, compound x disease, no patient) is imported by
the older `atlas_service.py`, not by atlas v2. None of these reads the patient. So:

| Check | Owner |
|---|---|
| A drug contraindicated with the risk area's own disease (silently left out of the list) | ALIS (list level) |
| Withdrawn / unmarketed drugs; the boxed-warning title on a list item | ALIS (list level) |
| The patient's OTHER conditions, current medications (both directions), kidney and liver labs, potassium, age, pregnancy, breastfeeding, against each ranked or audited candidate, as PLN evidence with a trace and sources | this ranker (`patient` block) |

The two do not duplicate: this layer never looks at the risk area's own disease (a patient's condition list may name it,
and then it is the patient's fact), and ALIS never sees a patient fact. A bridge that sends a patient gets, per item,
`safety` and `blocked`; it keeps its own list-level filtering as it is.

### Input

`patient` (optional) on `POST /atlas/rank`: the caller-patient schema of `/metta/run` and My Patient (`PatientIn`, so their
payload posts unchanged), plus the fields this layer reads: `medications` (free text: an ingredient, a salt form, a brand
or a written-out combination), `conditions` (a MeSH heading or entry term, a MeSH descriptor id, or a My Patient
questionnaire item such as `MCQ160B`), `prevalent_chd`, `age`, `sex` (must agree with the request's), `labs` (`egfr`,
`creatinine_clearance`, `creatinine`, `alt` and `ast` with the laboratory's `uln`, `potassium`; each `{value, unit}`),
`weight_kg`, `pregnant`, `breastfeeding` (female requests only). `id`, `smoking`, `markers`, `linage2` are accepted and not
read. Names are resolved by tables only (`data/atlas/safety_vocabulary.json`): no condition and no medication name is ever
looked up, logged or cached; an unknown one is listed in `patient_safety.not_checked` with the reason. eGFR is derived from
creatinine, age and sex by the race-free CKD-EPI 2021 equation (PMID 34554658) when not given; creatinine clearance by
Cockcroft-Gault (PMID 1244564, the equation the labels' renal tables use) when weight is given too. ALT / AST are read as
multiples of the given ULN; without it they are not checked (no default ULN is invented). A value outside a plausible range
is refused as a unit mistake (422 `invalid_patient`), never guessed.

### Facts (scripts/atlas/build_safety.py; rules in pln_chat/core/atlas_safety.py)

* **Relations**: NLM MED-RT through RxClass, per candidate of every pool: `ci_with` (a disease, MeSH), `ci_moa` (a
  mechanism class), `ci_chemclass` (a drug, when RxNorm has an ingredient of that exact name, else a chemical class).
  `ci_pe` (physiologic effect) is left out: it names no co-medication. Class members: RxClass `has_moa` (MED-RT, FDA SPL,
  DailyMed) and `has_chemical_structure` / `has_ingredient`. The reverse direction: a drug MED-RT contraindicates with a
  candidate's own ingredient or class, sourced to THAT drug's label.
* **Left out, each with the reason** (`dropped` in the vocabulary): hypersensitivity (`Drug Hypersensitivity`,
  `Hypersensitivity`, a relation with the candidate's own class, a class named only in an allergy sentence): the patient
  block has no allergy list. A chemical-STRUCTURE class the label does not name ("Amides", 339 drugs; "Pyrimidines";
  "Piperazines"): MED-RT uses it for an allergy to that chemistry or for the chemistry of an interacting drug a more specific
  relation names, so it names no co-medication. A reverse relation RxClass lists only transitively (its `classMembers` of a
  broad class such as "Enzyme Inhibitors" includes drugs contraindicated with any subclass): a reverse relation counts only
  when it is one of the partner drug's own MED-RT relations, exactly (1842 index hits left out at 2026-12-06).
* **Severity**, from the candidate's FDA label (openFDA, CONTRAINDICATIONS and BOXED WARNING sections; the matched sentence
  is quoted): named in the contraindications -> `Contraindicated`; else in the boxed warning -> `BoxedWarning`; else
  `Warning` (MED-RT lists it, the current label does not name it). A narrower MeSH descriptor the label names gets its own
  severity under the same relation (MED-RT "Liver Diseases", label "acute liver failure"). A condition the sentence
  QUALIFIES just before its name ("decompensated heart failure", "overt cardiac failure", "NYHA Class III or IV heart
  failure", "severe renal impairment", "active liver disease", "uncontrolled hypertension") is a `Warning` naming the
  qualifier: a diagnosis does not say which part of the condition the patient has (the beta-blockers' labels would
  otherwise block them for every heart-failure patient); an unqualified sentence of the boxed warning still counts at its own
  severity (pioglitazone: BoxedWarning for heart failure), and a curated lab record decides where the label gives a number. A
  drug MED-RT names is Contraindicated also when the contraindications name a class it belongs to ("strong CYP3A4
  inhibitors"). A drug contraindication the label makes conditional on another patient state ("... in patients with renal
  or hepatic impairment"), limits to a qualified part of a class ("strong", "moderate") or illustrates with other members
  ("statins extensively metabolized by CYP3A4 (lovastatin or simvastatin)") is a `Warning` unless the label names the
  patient's drug: a membership table cannot grade the part, and this rule does not combine two patient facts. "In patients
  who are taking X" is the interaction itself, not a condition.
* **Curated label records** (`data/atlas/safety_labels.json`, 19 at 2026-12-06): the numeric limits MED-RT cannot carry
  (eGFR, creatinine clearance, potassium, ALT / AST x ULN, age), each a verbatim label sentence that `build_safety.py
  verify` re-reads from the label of its set id; an unverified record is not rendered. A record that states a MED-RT
  relation as a lab limit (`restates`, e.g. metformin's "severe renal impairment (eGFR below 30)") shares its evidence
  unit, and when the patient's value is given the value decides that relation: the condition form is `superseded`.
* `atlas_safety_facts.metta` (generated; loaded only with a patient): `SafetyCondition`, `SafetyDrug`, `SafetyMember`,
  `SafetyLab`, `SafetyAge`. Provenance per unit is in the vocabulary JSON, never in the engine's text. At 2026-12-06: 382
  candidates, 864 condition facts, 1546 drug facts, 522 memberships, 18 lab and 1 age facts, 2372 relations (units), 461
  relations left out with the reason; MeSH terms of 183 chemical classes (`build_safety.py fetch --class-terms cache` reads
  them from the cache only: the MeSH SPARQL endpoint answered at under ten a minute that day).
* **Memory and time** (measured on the development Mac): a cardiovascular request with a patient peaks at 195 MB in its
  PeTTa child (191 MB without; the limit is 512 MB) and takes 1.6 s (1.5 s). The facts are loaded with the lines of other
  candidates kept when the request names no `candidates`, and the class memberships of drugs the patient does not take left
  empty (`atlas_safety.prune_facts`; line numbers kept).

### Reasoning (atlas_safety.metta; the read-out rule is unchanged)

* **The one severity table** (`atlas-safety-tier`, defined once; Python reads it from the engine): `Contraindicated` s 1.0
  (21 CFR 201.57(c)(5): the risk "clearly outweighs any possible therapeutic benefit"; blocks), `BoxedWarning` 0.75,
  `Warning` 0.5 (the floor: a stated risk with no size, as an unrated approval on the protective side), `DoseLimit` 0.25.
  Confidence = `(evidence-confidence MultipleHumanTrials)` for all: every finding rests on the drug's label review (or
  MED-RT, which indexes it), the same source and tier as an approval link. 0.75 and 0.25 are midpoints, an ordinal
  convention, not a measurement.
* The patient's facts are passed as arguments of the engine calls (`atlas-safety-condition`, `-medication` (the
  ingredient, or a class it is in through `SafetyMember`), `-lab`, `-age`), never loaded as text: they are not in the
  knowledge base, its `kb_version`, a cache or a log. With a patient, `kb_version` covers the two safety files (the same
  for every patient).
* A finding is one more piece of HARMFUL evidence: `(stv s c)` from the table, with one evidence unit per relation (fresh,
  after every link's and null's, so stamp-disjoint from every route; a relation reached twice counts once). It is revised
  into the harmful side with the routes by lib_pln's `Truth_Revision` (`atlas-combine`), and the side is read out by
  `atlas-side-value` as before: score = protective - harmful. A patient can only lower a score. With a patient, the harmful
  side reads "taking it harms this patient", of which worsening the disease is one way.
* A finding whose severity blocks (`atlas-safety-blocks`: Contraindicated) moves the item to `blocked`: scored, explained,
  ranked among the blocked, with `section: blocked` and `section_if_not_blocked`; `items` is ranked without it. A
  candidate with no counted route keeps its findings in `not_scored` (reported, not scored).

### Output (only with a patient; without one the response is byte for byte the pre-layer one)

Per item: `safety` ([] when none): `{severity, blocks, strength, confidence, finding (words), trigger, trigger_name,
patient_fact, relation {medrt, label, record, direction}, detail {label {set_id, section, quote}, basis}, unit, units,
combined, superseded, atom, file (facts file:line), rule, truth_rule, trace {conclusion, rule, truth, premises, sources,
into}}`, and `blocked`. The explanation's first bullet names every finding, its source and the label sentence; a blocked
item's summary says it is blocked and why. Top level: `blocked` and `patient_safety` (`checked`, `not_checked`, `notes`,
`findings`, `blocked`, `by_candidate`, `facts`, `scope`); `engine.safety` (the severity table as the engine gave it).
Audit verdicts carry `blocked: true`. The request log records `<patient block not logged>` for `patient` and
`<not logged>` for `pc_contributions` (`api._LOGGED_KEYS`; the same rule holds on every route that takes patient data,
pln_chat/API.md "The request log holds no patient data").

### Limits and decisions for the owner (taken 2026-12-06 without the owner)

1. The severity strengths (1.0 / 0.75 / 0.5 / 0.25) and one confidence tier for all findings.
2. A contraindication blocks; a boxed warning does not (it lowers the score by 0.64).
3. A condition is matched by MeSH, not by its severity: a label's "severe renal impairment" or "NYHA class III-IV heart
   failure" contraindicates any patient with the condition unless a lab record decides it. The sentence is quoted so a
   clinician sees the qualifier.
4. Conditional and qualified drug contraindications are Warnings unless the label names the patient's drug.
5. On-the-fly audit candidates (built at request time) get no safety facts; `patient_safety.not_checked` names them.
6. No allergy list: hypersensitivity relations are left out by design.
7. Labs are read once, not as trends ("persistent" ALT elevations, potassium "at initiation" are stated in the record's
   note and not checked). A lab value is not read as a diagnosis: a label's "hyperkalemia" or "renal insufficiency" is
   matched against the listed conditions, the values only against limits a label states in numbers (a potassium of 5.7 does
   not by itself trigger spironolactone's "hyperkalemia" contraindication; `patient_safety.notes` says so).
8. Matching a label sentence is word matching (MeSH terms, RxNorm names, class names and a short curated list of class
   short forms and qualifiers), not reading: an unusual phrasing can be missed or misread. Every finding quotes its
   sentence, so a reviewer sees what it rests on.

## Truth-value policies (added 2026-12-11)

Why: on the 11 Dec 2026 call the PLN team said our confidences are assumed and our update formulas not grounded. The rule
sets on the table disagree widely on the same route (rosuvastatin -> LDL cholesterol -> coronary heart disease, links
(0.5, 0.70) and (0.5, 0.75): confidence 0.47, 0.53, 0.01 or 0.81), so the truth-value rules are switchable and compared on
real cases, not chosen (`call_transcripts/action_points_2026-12-11.md`, package C).

What is switched and what is not. The chainer finds the routes as before, and the default numbers of a response are the
engine's, unchanged: with no `tv_policy` (or `"legacy"`) the response is byte for byte the one before this layer. With
another policy the SAME recorded routes are valued again in Python (`pln_chat/core/tv_policy.py`) and the read-out rule
above is applied again, unchanged, to the new truth values (`pln_chat/core/atlas_tv.py`): which routes exist, which are
counted, their evidence units, the nulls, the routes dropped for a null's study, the sections and what is blocked are the
engine's. "Best first" in the merge is by the policy's own `s * c`, so a policy can take a different route as a side's
best. The result is reported BESIDE the default, never in its place.

### Input

| Field | Values | Default | Notes |
|---|---|---|---|
| `tv_policy` | `legacy`, `libpln`, `beta_variance`, `uptake_v1` | `legacy` | any other name: 422 `invalid_tv_policy` |
| `tv_k` | a number > 0 | the policy's | the evidence count that gives confidence 0.5. Only `beta_variance` takes one (default 800, PeTTaChainer's; lib_pln and "Confidence at Uptake" use 1). For the other three k is fixed at 1 by their formulas: a different `tv_k` is refused with 422 `invalid_tv_k`, not ignored |

Both are in the request log's allowlist for `/atlas/rank` (they are not patient data).

A fifth name, `pettachainer`, is accepted where PeTTaChainer is installed (`bash scripts/setup_pettachainer.sh`): the
same routes and revisions valued by PeTTaChainer's own code in a child process, with `tv_k` as for `beta_variance`.
It is never the default and the Atlas tab does not offer it. Without the install: 503 `tv_policy_unavailable`; a chainer
that misses its deadline or dies: 504 or 502 `tv_policy_failed`. See `docs/pettachainer_spike/IN_RUNTIME.md`.

### The policies

One route is an ordered list of links `(strength, confidence)` from a premise (the candidate, certain: `(1.0, 1.0)`).
Routes of one sign with disjoint evidence units are combined by the policy's own merge. Every policy states its `k` and,
where it has one, its "without" side (P(conclusion | the premise does not hold), which our links do not state: unknown,
`(0.5, confidence 0)`); both are echoed in the output.

| Policy | A route | Combining routes | Source |
|---|---|---|---|
| `legacy` | s = product of the links' strengths; c = product of the confidences x 0.9^(hops - 1) | lib_pln `Truth_Revision` | what the service computes today (`pln_chainer.py`, `atlas_ranking.metta`); the port reproduces the engine to float precision |
| `libpln` | per link `Truth_ModusPonens`: s = s_premise x s_link + 0.02 x (1 - s_premise), c = c_premise x c_link; no per-hop discount | lib_pln `Truth_Revision` | `vendor/pln_fork/lib_pln_fork.metta` |
| `beta_variance` | per link, with the antecedent (a, Vz), the link as the "with" side (u, Va) and the "without" side (v, Vna): s = u a + v (1 - a); Var = a^2 Va + (1 - a)^2 Vna + (u - v)^2 Vz + Vz (Va + Vna); c from the variance by matching a Beta: nB = s (1 - s) / Var - 1, c = nB / (nB + k) | counts add: n = c k / (1 - c) | PeTTaChainer at `33cca34`, `third_party/pln_formulas/metta/truth_values.metta` (a Python port of the file as read; PeTTaChainer was not installed or run) |
| `uptake_v1` | s = a r + (1 - a) q0 per link; with the otherwise-rate q0 unknown the strength is the range [a r, a r + 1 - a]; c = c_premise x c_link | pooling by weight w = c / (1 - c), ranges end by end | Khellar Crawford, "Confidence at Uptake", working draft (the copy read on 2026-12-11), sections 3.8 and 9 |
| `sampled` (library only, not a request value) | Monte Carlo: each link drawn from the Beta its (s, c) implies at k; mean and variance of the result | as `beta_variance` | the check on `beta_variance`'s closed form, not a rule set |

The reference route under each (pinned in `tests/test_tv_policy.py`): `legacy` (0.25, 0.4725); `libpln` (0.26, 0.525);
`uptake_v1` strength in [0.25, 0.75] at confidence 0.525; `beta_variance` (0.50, 0.0135) at k = 800 and (0.50, 0.8104) at
k = 1. A route of one link from a certain premise is the link itself under every policy.

`uptake_v1` gives a range, and a ranking needs one number: the score reads the LOWER end (q0 = 0: the conclusion holds
only through the route), which makes its point values `legacy` without the per-hop discount. The range is reported too
(`strength_range`, `value_range`, `score_range`), and the choice is stated in the policy's `parameters`.

### Output (only with a non-default policy)

```json
{"items": [{"name": "Atorvastatin", "score": 0.51, "rank": 1, "...": "every default field, unchanged",
            "tv_policy": {"policy": "beta_variance(k=800)", "score": 0.5108, "rank": 1, "section_rank": 1,
                          "default": {"score": 0.51, "rank": 1, "section_rank": 1},
                          "protective": {"strength": 0.6005, "confidence": 0.8506, "value": 0.5108, "read_out": "revision",
                                         "best_route": {"...": "..."}, "revision": {"...": "..."},
                                         "supportive_value": 0.5108, "supportive_read_out": "revision", "null_revision": null},
                          "harmful": null,
                          "routes": [{"nodes": ["Atorvastatin", "Gene_HMGCR", "..."], "sign": "Neg", "kind": "mechanistic",
                                      "hops": 4, "stamp": [2, 8, 18, 23], "units": [2, 8, 18, 23],
                                      "strength": 0.7016, "confidence": 0.0261, "value": 0.0183, "variance": 0.0093,
                                      "default": {"strength": 0.4536, "confidence": 0.1201}, "combined": true}]}}],
 "tv_policy": {"policy": {"name": "beta_variance", "version": "beta_variance/1", "label": "beta_variance(k=800)",
                          "k": 800.0, "k_is_fixed": false, "source": "...", "formulas": {"route": "...", "combine": "..."},
                          "without": {"strength": 0.5, "confidence": 0.0, "known": false, "meaning": "..."},
                          "parameters": {}},
               "order": ["Atorvastatin", "..."], "default_order": ["Atorvastatin", "..."],
               "comparison": {"kendall_tau": 1.0, "n": 5, "moved": 0, "max_rank_change": 0, "top10_changed": false,
                              "top10_entered": [], "top10_left": []},
               "errors": [], "default": {"name": "legacy", "note": "..."}},
 "engine": {"...": "...", "tv_policy": {"name": "beta_variance", "version": "beta_variance/1", "k": 800.0, "...": "..."}}}
```

- Per item, `tv_policy` has the shape of the default read-out: `score`, `rank`, `section_rank`, both sides (the same keys
  as `protective` / `harmful` above), and each counted route with its truth value under the policy beside the default one
  (`default`). `combined` marks the routes the policy merged into the side. Only where they apply: `strength_range` (a
  route), `value_range` (a side) and `score_range` under `uptake_v1`; `variance` under `beta_variance`;
  `animal_lifespan` (`in_score` and its routes) and, with a patient, `safety` (each finding as a one-link harmful route)
  and the same block on every `blocked` item, with `tv_policy.blocked_order` at the top.
- `tv_policy.comparison` is the policy's order against the default order of the same response.
- An item whose record cannot be valued (a route that does not carry the truth value of each of its links) has
  `{"policy", "error"}` in place of the block, is listed in `tv_policy.errors` and is in neither order.
- `engine.tv_policy` is the policy's description: `name`, `version`, `k`, `k_is_fixed`, `without`, `parameters`, `source`
  and its formulas in words. The reasoning trace (`trace_level`) carries the same name, version and k at its head, and
  each conclusion and each step of it carries its truth value under the policy beside the default one (`tv_policy`); the
  rendered trace prints them.
- A stored response is enough: `atlas_tv.revalue_response(response, policy)` gives the same block offline, without the
  engine.

### What the comparison showed (2026-12-11)

`scripts/atlas/eval/tv_policy_report.py` ranks the 35 cardiovascular cases once and values the recorded routes under each
policy; the report is `docs/atlas_pln/eval/TV_POLICY_REPORT.md` (generated; numbers in `tv_policy_report.json`). In short:
`libpln` and `uptake_v1` (lower end) keep the overall top 10 in all 35 cases (mean Kendall tau 0.992 and 0.997 against
`legacy`); `beta_variance` at k = 800 gives every multi-link route a confidence of at most 0.0135, so the order becomes
the order of the direct links (mean tau 0.868; no score depends on multi-link routes by more than 0.008); at k = 1 the
same formulas let long routes outweigh direct trial links (mean tau 0.594; 216 of 350 top-10 names replaced). The cause
in both cases is the unknown "without" side. No policy is calibrated against outcomes yet; none is recommended here.

### Limits

1. The policies value recorded routes. They do not change which routes the chainer finds, so a policy under which the
   chainer itself would search or prune differently is not modelled.
2. `beta_variance` is a port of the formulas as read; it has not been compared with PeTTaChainer's own output.
3. Our links are one-sided (no "without" side, no counts) except where a two-arm trial states both (the next section,
   action point B6: 46 links). Everywhere else `beta_variance` and `uptake_v1` are run with that side unknown, which is
   what drives their results.
4. `libpln` chains `Truth_ModusPonens` over the links' recorded strengths, as the legacy product does; it does not
   re-derive the strengths from the stored links.
5. `sampled` is not a request value: it costs seconds per response and is a check, not a rule set.

## Two-arm trials as rules on both sides (added 2026-12-18)

Why: a link carries an effect read off its note's adjusted ratio at the constant of its evidence tier, so nothing in it
says how many people were observed, and PeTTaChainer's formulas ask a rule for something we never stored — how often the
consequent holds with the antecedent and how often without it, each with its evidence count. A two-arm trial already
states both (finding 3 of `call_transcripts/action_points_2026-12-11.md`, package B6).

What is stored. `data/atlas/two_sided_rules.json`, built by `scripts/atlas/two_sided_rules.py` from the study records
(`data/atlas/study_records.json`, package B2): for **46 links** and 11 facts of 27 papers, the outcome the link's note
rests on, the number with the event and the size of the group **on both sides**, and from them two readings of the same
two counts —

| Reading | Strength | Confidence | Used by |
|---|---|---|---|
| `rule` (the chainer's) | `u = P(outcome / treated)`, `v = P(outcome / comparison)` | each side's own group size, `c = n / (n + k)` | `CTVModusPonensFormula` through `tv_policy.Rule`; the worked examples |
| `effect` (the knowledge base's) | the crude risk ratio `u / v` through `(hr->strength-saturating hr k)`, the same map the build uses | both group sizes, `c = (n_t + n_c) / (... + k)` | `POST /atlas/rank` with `tv_two_sided` |

The two are not interchangeable: `u` is a frequency of the outcome, so a drug that works has a **small** `u`, while a
protective link's stored strength is large. `/atlas/rank` therefore uses the `effect` reading, which keeps the quantity,
the sign and the score's meaning; only where the question is the chainer's (a worked example, the report) is a link handed
over as a `Rule` with both frequency sides.

Input: `tv_two_sided` (boolean, default false; in the request log's allowlist). It needs a non-default `tv_policy`,
because the result is reported inside that block — otherwise 422 `invalid_tv_two_sided`. 503 `two_sided_rules_missing`
when the file has not been built: a request that asks for counts is never answered silently from the tiers.

Output: inside `tv_policy`, per item `two_sided.links_valued_from_counts` and one record per link replaced (its route,
the stored pair, the pair from the counts, and the trial's observations), and on the response `two_sided` with the file,
its schema, the number of trials and the totals. A link with no such trial keeps its stored pair. Which routes exist, the
read-out rule, the sign convention and every default field are untouched.

A trial reaches a link only when `from`, `to` and `sign` match **and**, where the recorded route names its papers, the
trial's PMID is one of them: one trial's counts never land on a link the knowledge base rests on another paper for.

What it changes (`docs/atlas_pln/eval/TWO_SIDED_REPORT.md`, generated, no engine needed):

- The strengths agree: 33 of 46 within 0.05 of the stored one, median absolute difference 0.03, and **the sign never
  differs**. The 13 that differ are 10 where the note's adjusted ratio is stronger than the two arms' crude ratio and 3
  where the build had no ratio at all and used the 0.5 floor.
- The confidences move, and `k` decides which way: the tier's 0.85 stands for 5.7 observations at k = 1 and 4,533 at
  k = 800, so at k = 1 all 46 links gain confidence (median +0.15) while at k = 800 25 of 46 **lose** it.
- A direct link's conclusion is its "with" side (`s = u a + v (1 - a)` with `a = 1`), so stating the "without" side does
  not move it. What the "without" side moves is a route: on the two-link route of finding 1 at k = 800, an unknown
  "without" side gives (0.50, 0.0135) while a real control-arm rate gives a strength of 0.25 to 0.48 at a median
  confidence of 0.82 — the 0.50 and the 0.0135 are artefacts of the missing side, not readings of the evidence.

Limits. Every trial we have states both arms of a **direct** compound -> disease link; no mechanism, biomarker, pathway
or animal hop states counts, so a multi-link route still falls back to the unknown "without" side on its other hops
(evidence ledger, B1 and B3-B5). The outcome a link rests on is often a trial's composite end point or death from any
cause and is often shared by several links of one drug; the record says which and how many. The counts are crude, with no
adjustment and no person-time. Which `k` biomedical evidence should use is still open (question 1 of the call): both are
reported and neither is preferred.

## One paper, one evidence unit

Added 2026-12-19 (item G13 of `ACTION_POINTS.md`). Opt-in, off by default, and off until decision 2 of the action points
(what counts as one observation) is recorded.

The read-out does not revise two routes together when they rest on one study ("Ranking": evidence units). A study's id is
written three ways: `PMID:<number>` in an `EvidenceId` or an `EffectSource` reference, a bare number in a `HumanNull`, and
the symbol `PMID_<number>` on a DrugAge row. The pooled DrugAge link (compound -> animal lifespan) carries its papers in
the third spelling and no `EvidenceId` names it, so by default a paper behind both that link and another link is two
studies, and the candidate's animal-lifespan route and the other route are revised together as independent evidence.

Input: `one_paper_one_unit` (boolean, default false; in the request log's allowlist). It needs no other field.

With it, the papers of each pooled DrugAge link are read with the one normalising function (`pln_chat/core/study_ids.py`)
and every other link that rests on one of them (an `EvidenceId` naming it, or an `EffectSource` reference citing it: the
rule a human null's study already follows) joins that link's evidence unit. The read-out rule is unchanged: of two routes
that share a unit the better stands and the other is left out of the revision (`combined: false`). The `tv_policy` blocks
follow, because they read the units the ranker recorded.

Output, only with the field: `engine.one_paper_one_unit.papers`, one record per paper joined (`paper`, the `spellings`
read, and each link with how it wrote the paper and how many papers it pools); the paper appears in
`engine.shared_evidence` and in the `study` of each route link that rests on it; `semantics.one_paper_one_unit`. Without
the field none of these exists and the response is byte for byte what it was.

Two properties of the rule as built. The unit is the whole pooled link, so the animal route is left out even when one of
its several papers is shared; leaving out only that paper would mean pooling the rows again without it. And the route
left out is the weaker one under the rule set in use, so it differs between `legacy` and `beta_variance` at k = 1. Two
Atlas links that cite one paper are joined by an `EvidenceId` only, as before.

What it changes, measured on the 35 cardiovascular cases: `docs/atlas_pln/eval/STUDY_ID_REPORT.md` (generated by
`python -m scripts.atlas.eval.study_id_report`), which also lists every place a study id is compared, in Python and in
the engine. The engine itself compares only the integer units Python hands it (`StampDisjoint`), so no `.metta` file
changes and the knowledge-base version is the same with and without the field.

## Files and owners

| Workstream | Branch | Owns |
|---|---|---|
| A. LinAge2 PC layer and pathways | `atlas-pln-a` | `atlas_linage2_pc.metta`, `atlas_pathways.metta`, `data/atlas/pc_groups*.json`, `data/atlas/pathways*.json`, `scripts/atlas/build_pc_layer.py`, `tests/test_atlas_pc_layer.py` |
| B. CVD compound evidence | `atlas-pln-b` | `atlas_compounds_cvd.metta`, `data/atlas/compounds_cvd*.json`, `scripts/atlas/build_compounds.py`, `tests/test_atlas_compounds.py`; may add categories to `epistemic_calibration.metta` (flag it) |
| C. Ranker, stack and endpoint | `atlas-pln-c` | `pln_chat/core/atlas_ranker.py`, `atlas_ranking.metta`, the `ATLAS_STACK` entry in `pln_chat/core/pln_runner.py`, the `/atlas/rank` route in `pln_chat/api.py`, `tests/test_atlas_ranker.py`, `tests/fixtures/atlas/`; the explanations and the UI tab (2026-11-29): `pln_chat/core/atlas_explain.py`, `pln_chat/atlas_tab.py`, `tests/test_atlas_explain.py` |
| F. Causal biomarker layer (2026-11-29) | `atlas-pln-c` | `atlas_biomarkers_cvd.metta`, `data/atlas/biomarkers_cvd.json`, `scripts/atlas/build_biomarkers.py`, `tests/test_atlas_biomarkers.py`, the `MendelianRandomization` tier |
| D. Blind comparison harness | `atlas-pln-d` | `scripts/atlas/eval/`, `docs/atlas_pln/eval/`, `tests/test_atlas_eval.py` |
| Risk areas (2026-12-05) | `atlas-pln-audit-risks` | `atlas_compounds_risks.metta`, `data/atlas/risk_areas.json`, `data/atlas/compounds_risks.json`, `data/atlas/outcomes_risks.json`, `data/atlas/compound_names.json`, `scripts/atlas/build_risk_pools.py`, `pln_chat/core/atlas_evidence.py`, `tests/test_atlas_risk_pools.py` |
| Audit mode (2026-12-05) | `atlas-pln-audit-risks` | `pln_chat/core/atlas_names.py`, `pln_chat/core/atlas_sources.py`, `pln_chat/core/atlas_audit.py`, `tests/test_atlas_audit.py` |
| Layers of the other risk areas (2026-12-06) | `atlas-pln-risk-layers` | `atlas_layers_risks.metta`, `data/atlas/layers_risks.json`, `scripts/atlas/build_risk_layers.py`, `tests/test_atlas_risk_layers.py`; the records with `added` in `data/atlas/pathways.json`; `scripts/atlas/pc_sensitivity.py`, `docs/atlas_pln/pc_sensitivity/` |
| Truth-value policies (2026-12-11) | `tv-policy-layer` | `pln_chat/core/tv_policy.py`, `pln_chat/core/atlas_tv.py`, `tests/test_tv_policy.py`, `scripts/atlas/eval/tv_policy_report.py`, `docs/atlas_pln/eval/TV_POLICY_REPORT.md`, `docs/atlas_pln/eval/tv_policy_report.json`, the `tv_policy` and `tv_k` fields of `/atlas/rank` |
| Two-arm trials on both sides (2026-12-18) | `two-sided-rules` | `scripts/atlas/two_sided_rules.py`, `data/atlas/two_sided_rules.json`, `docs/atlas_pln/TWO_SIDED_RULES.md`, `scripts/atlas/eval/two_sided_report.py`, `docs/atlas_pln/eval/TWO_SIDED_REPORT.md`, `docs/atlas_pln/eval/two_sided_report.json`, `tests/test_two_sided_rules.py`, the `Rule` type of `pln_chat/core/tv_policy.py`, the two-sided functions of `pln_chat/core/atlas_tv.py` and the `tv_two_sided` field of `/atlas/rank` |
| One paper, one evidence unit (2026-12-19) | `action-points/g13-study-ids` | `pln_chat/core/study_ids.py`, `scripts/atlas/eval/study_id_report.py`, `docs/atlas_pln/eval/STUDY_ID_REPORT.md`, `docs/atlas_pln/eval/study_id_report.json`, `tests/test_atlas_study_ids.py` |
| Patient safety (2026-12-06) | `atlas-pln-patient-safety` | `pln_chat/core/atlas_safety.py`, `atlas_safety.metta`, `atlas_safety_facts.metta`, `scripts/atlas/build_safety.py`, `data/atlas/safety.json`, `data/atlas/safety_labels.json`, `data/atlas/safety_vocabulary.json`, `tests/test_atlas_safety.py`, the `patient` fields of `/atlas/rank` |

C and D start before A and B exist: they build against a small fixture KB under `tests/fixtures/atlas/` that follows
this contract (C writes it first and commits it early; D may copy it). Integration (merging A-D into `atlas-pln`,
running the suites, running the comparison) is done by the coordinating session.
