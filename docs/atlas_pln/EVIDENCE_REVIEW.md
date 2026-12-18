# Evidence review for the 11 December action list

18 December 2026 · Local integration branch `igor/kb-evidence`, based on `main` at `4f04798`.

## B7 · What changed

The [original audit](STUDY_RECORDS.md#what-the-reading-turned-up-about-the-knowledge-base) contains 56 observations across seven categories. Several concern the same paper. This review separates corrections to source descriptions from decisions that would change scores. The two compound builders now share one formatter. All 115 changed source notes keep their original study identities and outcome pointers. None of the stored Effect strengths or confidences changed.

| Original category | Count | Disposition |
|---|---:|---|
| Outcome differs | 27 | Display the actual endpoint wherever the trial snapshot supplies one. SAVE, SOLVD, WARIS and 4S report all-cause death. The general fracture links include vertebral outcomes. B1 must specify when a composite, subtype, mortality or surrogate can grade a broader disease link. Mechanism and biomarker links still need that review. |
| Exposure or comparison | 8 | Fixed the [COMPASS](https://pubmed.ncbi.nlm.nih.gov/28844192/) combination and aspirin comparator. Added the dose or route for [PEGASUS](https://pubmed.ncbi.nlm.nih.gov/25773268/), [RE-LY](https://pubmed.ncbi.nlm.nih.gov/19717844/) and [MENSA](https://pubmed.ncbi.nlm.nih.gov/25199059/). Review WHIMS combination attribution, the two glucose versus HbA1c observations and the veterinary review before changing inference. |
| Interval level | 1 | [Val-HeFT](https://pubmed.ncbi.nlm.nih.gov/11759645/) now stores bounds under `ci` with `ci_level=0.975`. Generated notes and the study ledger preserve 97.5%. |
| Evidence kind | 4 | Metformin uses UKPDS 34 (9742977) for HbA1c. [The snapshot](../../data/atlas/biomarkers_cvd.json) adds 28770324 through `also_study_ids` to prevent double counting overlapping studies. Keep that ID. In B1 distinguish overlap from direct support. Check study design for 7477143 and 23602502 and separate animal and observational evidence for 27841876. |
| Paper does not report the claim | 5 | Val-HeFT supplies a heart-failure composite, including when it bounds the MI and coronary links. Torsemide inherits the loop-diuretic estimate under [the class rule](../../data/atlas/layers_risks.json). The review does not name torsemide. Decide whether to allow these transfers. Check smoking specificity for 16322783 and full-text support for 27533157 and 36260985. |
| Opposite exposure change | 5 | Preserve the recorded directions. The individual observations describe consistent reversals. Check units and orientation when B1 defines continuous exposures. |
| Source of number | 6 | Label the derived SAVE, [SOLVD](https://pubmed.ncbi.nlm.nih.gov/2057034/) and WARIS ratios as relative risks. The original reductions and derivations remain available. Retain the adjustment, full-text and follow-up distinctions for 13678870, 19482214 and 28237263 in the audit. |

The comparisons above use the committed records and selected publication checks. A complete independent reread of the 195 papers is outside this review. A named endpoint makes a mismatch visible. It does not establish that the trial estimates the broader effect.

## B3 · Signed DrugAge estimates

Run from the repository root after `bash scripts/run_etl.sh`.

```sh
python scripts/atlas/drugage_species.py > build/drugage_species.csv
```

The [pooling function](../../pln_chat/ontology/drugage_species.py) groups by compound, species and PMID. It averages signed lifespan changes in percent within each paper, then averages those paper means with equal weights. The CSV lists the contributing PMIDs. The function also returns their row IDs. Missing changes are excluded, a reported zero contributes to the mean, and a duplicated row ID contributes once within its paper. The input has 3,423 rows, 51 missing changes and 1,320 groups with data.

For resveratrol the mouse estimate is +2.00% (6 rows, 2 papers), the fruit fly estimate is +1.74% (76 rows, 4 papers), and the water flea estimate is −9.70% (4 rows, 1 paper). These describe lifespan changes in the reported species. Equal weighting is a provisional choice because the export lacks cohort sizes. Doses, sexes and possibly overlapping cohorts remain unresolved. No human mortality score or confidence is assigned. Keep the live ranker on its existing policy until B1 settles how to transform the effect and combine species.

## B4 · Mapping to review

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

B1 needs to decide whether reliability modifies confidence or belongs in a separate rule. Avoid applying a factor twice when a tier has already contributed to a stored truth value.

## F6 · Question prepared for Hedra

Which databases should ALIS consume in the first integration, and which should only be available for lookup? The local candidates include DrugAge, GenAge human and model organisms, CellAge interventions and signatures, GrimAge, NHANES, Atlas and parsed papers. For GenAge model organisms, can ALIS supply the publication, manipulation and group sizes?

This is a draft. The expected list has not been confirmed.
