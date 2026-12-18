# Evidence review for the 11 December action list

18 December 2026 · See the [action-point handoff](HANDOFF_2026-12-18.md) for the review order and open decisions.

## B7 · What changed

The [original audit](STUDY_RECORDS.md#what-the-reading-turned-up-about-the-knowledge-base) contains 56 observations across seven categories. Several concern the same paper. The first pass corrected 115 source notes. A second pass changed the evidence used for ranking.

- Val-HeFT reports a heart-failure composite. The builder excludes that trial as a ceiling for myocardial infarction and coronary disease. Removing only the ceiling would have raised the cardiovascular score from 0.3323 to 0.425 because the approval fallback would outrank the measured trial.
- The apparent second source was generic label language about blood-pressure reduction. The shared approval check now rejects that sentence, including spelling and section-number variants. It still accepts independent corroboration. This removes 39 approval attributions from the current snapshot. In 38 cases the compound leaves the corresponding risk pool. Eplerenone retains its coronary trial link without an approval claim. The source snapshot stays available for review. These changes concern evidence in the KB and do not determine regulatory status.
- In the [worked cardiovascular request](../pln_examples/README.md), 108 candidates receive scores, previously 110. The three worked compound scores are unchanged. The stored agreement comparison retains the three retired first-read pointers, while the active ledger has 331 paper–link pairs. Eplerenone’s new candidate reason points to the previously reviewed coronary outcome.
- The ledger explicitly tags 81 class estimates, nine parent ceilings and one overlap-only citation. The tag describes the role of a citation. It does not grant independent support or change a class discount.

| Original category | Count | Disposition |
|---|---:|---|
| Outcome differs | 27 | Display the actual endpoint wherever the trial snapshot supplies one. SAVE, SOLVD, WARIS and 4S report all-cause death. The general fracture links include vertebral outcomes. B1 must specify when a composite, subtype, mortality or surrogate can grade a broader disease link. Mechanism and biomarker links still need that review. |
| Exposure or comparison | 8 | Fixed the [COMPASS](https://pubmed.ncbi.nlm.nih.gov/28844192/) combination and aspirin comparator. Added the dose or route for [PEGASUS](https://pubmed.ncbi.nlm.nih.gov/25773268/), [RE-LY](https://pubmed.ncbi.nlm.nih.gov/19717844/) and [MENSA](https://pubmed.ncbi.nlm.nih.gov/25199059/). Review WHIMS combination attribution, the two glucose versus HbA1c observations and the veterinary review before changing inference. |
| Interval level | 1 | [Val-HeFT](https://pubmed.ncbi.nlm.nih.gov/11759645/) now stores bounds under `ci` with `ci_level=0.975`. Generated notes and the study ledger preserve 97.5%. |
| Evidence kind | 4 | Metformin uses UKPDS 34 (9742977) for HbA1c. [The snapshot](../../data/atlas/biomarkers_cvd.json) adds 28770324 through `also_study_ids` to prevent double counting overlapping studies. The ID remains for deduplication and now carries the overlap-only role. Check study design for 7477143 and 23602502 and separate animal and observational evidence for 27841876. |
| Paper does not report the claim | 5 | Removed the MI and coronary attributions of Val-HeFT. Torsemide inherits the loop-diuretic estimate under [the class rule](../../data/atlas/layers_risks.json). The review does not name torsemide. Decide whether to allow these transfers. Check smoking specificity for 16322783 and full-text support for 27533157 and 36260985. |
| Opposite exposure change | 5 | Preserve the recorded directions. The individual observations describe consistent reversals. Check units and orientation when B1 defines continuous exposures. |
| Source of number | 6 | Label the derived SAVE, [SOLVD](https://pubmed.ncbi.nlm.nih.gov/2057034/) and WARIS ratios as relative risks. The original reductions and derivations remain available. Retain the adjustment, full-text and follow-up distinctions for 13678870, 19482214 and 28237263 in the audit. |

The comparisons above use the committed records and selected publication checks. A complete independent reread of the 195 papers is outside this review. A named endpoint makes a mismatch visible. It does not establish that the trial estimates the broader effect.

## B3 · Signed DrugAge estimates in Atlas

Run from the repository root after `bash scripts/run_etl.sh`.

```sh
python scripts/atlas/drugage_species.py > build/drugage_species.csv
```

The [pooling function](../../pln_chat/ontology/drugage_species.py) groups by compound, species and PMID. It averages signed lifespan changes in percent within each paper, then averages those paper means with equal weights. The CSV lists the contributing PMIDs. The function also returns their row IDs. Missing changes are excluded, a reported zero contributes to the mean, and a duplicated row ID contributes once within its paper. The input has 3,423 rows, 51 missing changes and 1,320 groups with data.

For resveratrol the mouse estimate is +2.00% (6 rows, 2 papers), the fruit fly estimate is +1.74% (76 rows, 4 papers), and the water flea estimate is −9.70% (4 rows, 1 paper). These describe lifespan changes in the reported species. Equal weighting is a provisional choice because the export lacks cohort sizes. Doses, sexes and possibly overlapping cohorts remain unresolved.

`POST /atlas/rank` now accepts `drugage_species`. Omitting it keeps the legacy fold. The optional `signed_species_v1` uses a single species throughout, including the vertebrate translation decision. It scales the absolute mean by the existing half-saturation rule. Each paper contributes the mean native row confidence once. The current revision formula combines those paper confidences. Zero creates no directional route. The report in `engine.drugage_policy` preserves neutral observations, row IDs, papers and estimates.

For the same Resveratrol request (cardiovascular disease, male, PC1M, early window), PeTTa returned the following scores. These compare model settings on the integrated KB. They do not estimate treatment benefit.

| Setting | Lifespan change | Ranker score |
|---|---:|---:|
| Default directional fold | Mixed species | 0.079763 |
| Mus_musculus | +2.00% | 0.045344 |
| Caenorhabditis_elegans | +15.93% | 0.158683 |

Run `python scripts/atlas/itp_cohorts.py > build/itp_cohorts.csv` for a fresh review sheet of 164 rows from 15 publications. Use a different output name after recording measurements. The DrugAge export lacks cohort sizes. Verify each paper’s denominators, sex, analysis population and shared controls before entering any counts. The estimator does not consume the blank worksheet.

## B4 · Shared source valuation

Use `GET /genes/GHR?valuation=tier` for a per-record preview. `valuation=separate` exposes the factor without assuming an observation count. Omitting the parameter preserves the existing response. `infer=true` continues to request the independently identified PeTTa inference.

The [export](../../scripts/atlas/value_sources.py) includes all four gene tables and the four GrimAge associations. Each record carries a statement kind, effect direction, optional strength and confidence, a tier, and factor provenance. It leaves missing strengths unset. No model-organism statement is promoted to a direct human effect.

```sh
python scripts/atlas/value_sources.py > build/source_valuations.jsonl
python scripts/atlas/value_sources.py --mode separate > build/source_valuations_separate.jsonl
```

Of 4,724 records, 927 of 949 CellAge interventions have a direction. Their preview uses the inference rule. All 1,259 expression rows use an association strength of 0.65 with provisional InVitro reliability. The 307 human GenAge rows carry selection reasons only. The model-organism preview separates the reported change from the gene’s annotated influence and computes a magnitude for 1,050 of 2,205 rows using the lifespan saturation rule. Its reliability follows the existing species-to-tier mapping. GrimAge preserves the current hazard-ratio strength buckets and uses Epidemiological in the preview.

### Existing defaults and review points

| Source | Current representation | What to keep distinct in the ledger |
|---|---|---|
| [CellAge interventions](../../cellage_etl.py) | ETL strength 0.82 or 0.78, confidence 0.78 with context deductions of 0.08 and 0.05. [Inference](../../kb/rules/cellage_calibration.metta) uses 0.70 and InVitro 0.35. | Preserve intervention, cell context, direction and paper. Choose one valuation at inference. |
| CellAge signatures | The ETL clips 1 − p to 0.55–0.95. All 1,259 generated rows reach 0.95. The intervention rules exclude them. | Preserve association, expression direction and p-value separately from causal evidence. |
| [GrimAge](../../kb/rules/evidence_calibration.metta) | Four Lu 2019 associations borrow MultipleHumanTrials 0.85. | Retain predictor, scale, outcome and cohort provenance. Review a separate observational category. |
| [GenAge](../pln_examples/genage.md) | Nine selection-basis weights are defined. No ranking rule uses them. Model-organism rows lack a study count. | Separate human selection reasons from model-organism perturbations. Require provenance for study weights. |

## B5 · Reliability inventory

The [tier definitions](../../kb/rules/epistemic_calibration.metta) are the source of all 12 current values. These are project assumptions. No empirical estimate of their numerical reliability was found. The unused RCT_Human confidence of 1.00 was removed. Its legacy symbol remains readable.

| Tier | Value | Basis or current use |
|---|---:|---|
| ITP_Positive, ITP_Negative | 0.90 each | [DrugAge](../../kb/rules/drugage_calibration.metta) gives both ITP result directions the same reliability. |
| MultipleHumanTrials | 0.85 | [Atlas](../../scripts/atlas/build_compounds.py) uses this for approval or replicated trial evidence. GrimAge borrows it. |
| MendelianRandomization | 0.75 | The tier file explains the ordering between one and multiple trials for the direction of genetic estimates. |
| SingleHumanTrial | 0.70 | The compound builder maps one randomized trial to this category. |
| AnimalStudies_Replicated | 0.65 | Replicated animal evidence, also reused for mechanistic consensus. |
| Epidemiological | 0.60 | Observational cohort mapping in the compound builder. |
| MechanisticReview | 0.55 | The tier file places a directional mechanism review between one animal study and a cohort. |
| AnimalStudies_Single | 0.50 | Single animal study prior. |
| Preprint | 0.40 | Publication-status prior. |
| InVitro | 0.35 | CellAge interventions and the fallback for unclassified DrugAge species. |
| TraditionalUse | 0.20 | Traditional-use prior. |

[Valuation](../../pln_chat/ontology/valuation.py) reads the 12 active tier constants and nine GenAge selection factors directly from their MeTTa declarations. Overrides require a value strictly between zero and one and a nonempty provenance string. Pass a JSON file with `--factors` to the export. The following example is for sensitivity testing only.

```json
{"InVitro": {"value": 0.30, "source": "sensitivity run, uncalibrated"}}
```

The Python entry point `core.atlas_ranker.rank(request, reliability=overrides)` accepts tier overrides and records their sources in the engine output. It uses the existing override path exactly once. It rejects GenAge selection factors, unknown names and simultaneous `tier_overrides`. No HTTP caller can change the constants.

`Reliability.apply("tier")` returns the factor. With explicit count n and positive k, `separate` returns n/(n+k) and leaves the factor outside, while `discount` multiplies that confidence by the factor once. No k is chosen for a source row. The factor is not applied a second time to the native DrugAge confidence. Whether to use these modes or an explicit inference rule remains a joint decision.

## F6 · Question prepared for Hedra

Which databases should ALIS consume in the first integration, and which should only be available for lookup? The local candidates include DrugAge, GenAge human and model organisms, CellAge interventions and signatures, GrimAge, NHANES, Atlas and parsed papers. For GenAge model organisms, can ALIS supply the publication, manipulation and group sizes?

This is a draft. The expected list has not been confirmed.
