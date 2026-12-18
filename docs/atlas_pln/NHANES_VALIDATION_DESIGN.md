# NHANES validation on held-out participants: design pass (G3)

**As of 18 December 2026.** Item G3 of `ACTION_POINTS.md`. This is a design document. No ETL was run, no NHANES file was downloaded, and no figure here is computed from NHANES microdata. Anything not read from a source is marked **unverified**.

## Verdict

A validation on held-out NHANES participants is feasible, but not of the thing the call had in mind. The death records can test the **relevance layer** the ranker reads (the LinAge2 table that says which principal-component group goes with which cause of death) and the **clock port** (`pln_chat/core/linage2_model.py`) on people the clock never saw. They cannot test the **intervention ranking**. There are three reasons, and the third is structural. NHANES records one snapshot of prescriptions and then deaths, so any drug comparison is confounded by indication. The treatment changes the very lab values the PC groups are computed from. And by the read-out rule the PC groups never reorder an area's approved drugs (`CONTRACT.md`); they only reorder compounds with no approval for the area, which almost nobody in NHANES takes. The usable cohort is small: only NHANES 2003–2004 is both outside the paper's training and test waves and still carries NT-proBNP, the second-largest weight in the clock, and its men lack the iron panel. NHANES III is a second option with the longest follow-up and no NT-proBNP. Nothing needed is on this machine. The realistic piece of work is about two weeks for 2003–2004, and its result would be a finding about the LinAge2 table more than about PLN.

## 1. What LinAge2 was trained and tested on

According to PubMed Central full text of the two papers:

| Fact | Source and quoted sentence |
|---|---|
| LinAge2 trained on 1999–2000, tested on 2001–2002 | Fong S, Denisov KA, Nefedova AA, Kennedy BK, Gruber J. *LinAge2: providing actionable insights and benchmarking with epigenetic clocks.* npj Aging 11:29 (2025). PMID 40268972, PMC12019333, [doi:10.1038/s41514-025-00221-4](https://doi.org/10.1038/s41514-025-00221-4). "Like LinAge, we trained LinAge2 in the National Health and Nutrition Examination Survey (NHANES) IV 1999-2000 wave before testing it in the 2001–2002 wave." |
| Exclusions | Same paper, Methods: "For the NHANES IV 1999–2002 waves, we excluded participants top-coded at age 85 years, as we could not ascertain the exact CAs of these adults, and participants who died from accidental deaths, as these were deemed to be not age-related." |
| Test set size | Same paper, Fig. 1e legend: "in predicting future mortality (n = 2036)". |
| How the PC-to-outcome associations were made | Same paper, Methods: "For each parameter, we attempted to predict status (diseased/compromised or not) using multivariate logistic regression with the clock PCs as covariates." Fig. 2 legend: "Associations of PCs with specific causes of death at (a, b), 10–20 year and (c, d), 0–5 year follow-up". |
| The earlier clock used the same split and age range | Fong S, Pabis K, Latumalea D, et al. *Principal component-based clinical aging clocks identify signatures of healthy aging and targets for clinical intervention.* Nat Aging 4:1137–1152 (2024). PMID 38898237, PMC11333290, [doi:10.1038/s43587-024-00646-8](https://doi.org/10.1038/s43587-024-00646-8). "In the present study, we included adults aged 40–84 years, recruited for the 1999–2000 and 2001–2002 cohorts." |
| Mortality follow-up the authors used | Same paper: "Linked mortality data were obtained from the National Death Index and are available from 1 January 1999 until 31 December 2019." |
| The authors already validated the earlier clock outside these waves | Same paper: "To address this concern, we used data from NHANES III, which was a study preceding NHANES IV that ran from 1988 to 1994." and "Of all LinAge parameters, only one (NT-proBNP) was not recorded as part of NHANES III". |

What the repository adds: `data/linage2/linage2_model.json` (extracted from `Rejuve/LinAge2-Python` at `d0b9973`) records a training set of 1,045 men and 1,034 women aged 40.0 to 84.9, and an upstream artifact named `mergedDataNHANES9902.csv`, consistent with the paper.

**Unverified:**

- The LinAge2 supplement is not in the PMC full text. Supplementary Tables 1 to 5 (baseline characteristics, parameters, PC loadings, Cox weights, the PC interpretation table) were not read.
- Which waves the Fig. 2 associations, and so Supplementary Table 5, were fitted on. The main text does not say. If both waves were used, 2001–2002 is not held out for the comparison in section 5.2.
- The paper says LinAge2 removes the need for total cholesterol, HDL and triglycerides. The upstream artifacts our port is extracted from still derive LDL from those three. The port follows the artifacts.

## 2. Cycles with a public Linked Mortality File outside training

The NCHS page "Public-Use Linked Mortality Files" (https://www.cdc.gov/nchs/data-linkage/mortality-public.htm, page dated 7 July 2026, read 18 December 2026) lists public-use files for "NHANES (1999–2018)" and NHANES III, under the heading "2019 public-use", and says: "Linked public-use files are available from a previous linkage." The same page says the linked files "have been updated with mortality follow-up data through December 31, 2022", under a "2022 restricted-use" heading. So the public file still ends on 31 December 2019; follow-up to 2022 needs an application to the NCHS Research Data Center. The 2017–March 2020 sample is linked but not in the public list.

The page also says: "For certain records, the follow-up time or underlying cause of death were substituted with synthetic values." and "Information about whether a person is alive or dead was not changed." This matters for section 5.2, which uses cause of death.

Follow-up below is arithmetic on calendar dates (examination year to 31 December 2019), not a statistic from the files.

| Cohort | Relation to LinAge2 | Follow-up to end of 2019 | Paper's 0–5 year window | Paper's 10–20 year window |
|---|---|---|---|---|
| NHANES III, 1988–1994 | outside; used by the authors for the earlier clock | 25 to 31 years | covered | covered |
| 1999–2000 | **training** | 19 to 21 years | | |
| 2001–2002 | held out of the fit; **the paper's own test wave** | 17 to 19 years | covered | covered to year 17 |
| 2003–2004 | outside both | 15 to 17 years | covered | years 10 to 15 only |
| 2005–2006 | outside both | 13 to 15 years | covered | years 10 to 13 only |
| 2007–2008 | outside both | 11 to 13 years | covered | barely |
| 2009–2010 | outside both | 9 to 11 years | covered | no |
| 2011–2014 | outside both | 5 to 9 years | covered | no |
| 2015–2018 | outside both | 1 to 5 years | incomplete | no |

The public file's cause field is `UCOD_LEADING`, ten categories (`nhanes_common.py`, quoted from CDC's read-in program). The eight causes of death the LinAge2 table uses map onto them one to one: cardiovascular disease to 001 (diseases of heart), cancer 002, chronic lung disease 003, stroke 005, Alzheimer's disease 006, diabetes 007, pneumonia 008 (influenza and pneumonia), chronic kidney disease 009 (nephritis, nephrotic syndrome and nephrosis). 004 is accidents, which the paper excludes; 010 is everything else. That the paper used this recode is **unverified** but the match is exact.

## 3. Inputs the principal components need, and which cycles carry them

The clock takes 59 inputs (`linage2_model.json`, `features`): 54 laboratory and examination values, LDL derived from three more (total cholesterol, HDL, triglycerides), the urine albumin to creatinine ratio, and three scores built from 26 questionnaire items. A participant's PC values are the standardized inputs projected on the sex-specific loadings.

Checked against CDC's documentation pages on 18 December 2026 (documentation only; no data file was opened):

| Input | 2003–2004 | Later cycles |
|---|---|---|
| NT-proBNP (`SSBNP`) | Present. File `SSBNP_A` covers all of 1999–2004: "Sera from stored surplus specimens in the NHANES 1999-2004 cycles were tested for NT-proBNP." Only participants who consented to storage; own weights `WTSSCB2Y`, `WTSSCB4Y`. | **Absent** after 2004. |
| CRP (`LBXCRP`, mg/dL) | Present (`L11_C`), age 1 and older. | mg/dL in 2005–2006 (`CRP_D`); a different assay in mg/L from 2015–2016 (`LBXHSCRP`). No CRP in 2011–2014 per `docs/nhanes_integration.md` (**unverified**). |
| Serum folate, vitamin B12 | Present (`L06NB_C`), age 1 and older. | **Unverified.** |
| Ferritin (`LBDFERSI`) | **Children 1–5 and women 12–49 only** (`L06TFR_C`). Missing for every man and every woman of 50 and over. | Same restriction in 2005–2006; ages 12 and over again in 2017–2018. |
| Iron, TIBC, transferrin saturation | **Ages 3–5 and women 12–59 only** (`L40FE_C`). Missing for every man and every woman of 60 and over. | **Unverified.** |
| Blood pressure averages (`BPXSAR`, `BPXDAR`) | Variables **absent** from `BPX_C`; the four readings `BPXSY1–4`, `BPXDI1–4` are there, so the average must be recomputed by CDC's rule. Pulse (`BPXPLS`) present. | **Unverified.** |
| Medical conditions (`MCQ…`) | 13 of the 14 items present; `MCQ160I` (thyroid) is absent under that name. | **Unverified.** |
| Blood count, biochemistry panel, HbA1c, cotinine, urine albumin and creatinine, BMI, the other questionnaire items | Expected present. **Unverified**; some names change between cycles (`KIQ020`, `HUQ050`, the HDL variable). | **Unverified.** |

What this means, using the weights in the committed model file (rank by absolute weight among the 59 inputs; these are model parameters, not new NHANES statistics):

- NT-proBNP is rank 2 for both sexes. Every cycle after 2004, and NHANES III, lacks it. The clock still runs with it imputed, as it does for a patient who has no NT-proBNP, but the PC groups it loads on are then partly the cohort median.
- In 2003–2004 a man has at most 55 of 59 inputs. The four missing are TIBC (rank 10 for men), transferrin saturation (28), ferritin (39) and iron (44). A woman of 50 to 59 lacks ferritin (rank 7 for women); from 60 she lacks all four.
- No cycle outside 1999–2002 has the full input set. 2003–2004 is the closest.

## 4. What is present locally, and what would have to be fetched

**Present:** the port of the clock with its parameters (`data/linage2/linage2_model.json`); the readers and survey statistics in `nhanes_common.py` (XPORT reader with the zero fix, the 2019 mortality layout, weighted Kaplan–Meier and Aalen–Johansen, design-based standard errors); the mortality ETL, which emits baseline risks by age band and sex, not person-level rows; `data/nhanes/MANIFEST.tsv`, which lists 1999–2002 files for nine analytes only; the PC table as `atlas_linage2_pc.metta` and `data/atlas/pc_groups.json`.

**Not present:**

- Any NHANES microdata. No `.XPT` and no mortality `.dat` exists in this worktree, the main checkout, or the sibling project folders. `build/` in the main checkout holds only the HAGR outputs. (Downloads, Documents and Desktop were not searched.)
- **The PC loadings and the Cox weights per PC.** The model file holds only their product, one weight per input per sex (`w_months_per_sd`). That is enough for the biological age and not enough for a participant's PC values. They are in Supplementary Tables 3 and 4 of the paper, and in `Rejuve/LinAge2-Python` (`vMatDat99_M_pre.csv`, `vMatDat99_F_pre.csv`, `cox_full_*.joblib`, `coxCovsTrain*.csv`), of which there is no local checkout.
- **The rule that turns PC values into the groups ALIS sends.** The ranker receives `pc_groups`, strongest first. ALIS reads them from its backend (`latest_heatmap.total_pc_contributions`, and `contributing_pcs` per risk; `chatbot-ALIS/app/services/rag.py`). How the backend picks them is not in either repository. **Unverified.**
- Supplementary Table 5 itself. Our copy is ALIS's transcription, never checked cell by cell (`pc_groups.json`, `not_verifiable`).

**To fetch for 2003–2004** (all public, no registration; CDC's `.XPT` pattern in `data/nhanes/README.md`). Names marked * were confirmed on CDC's documentation pages; the rest follow the `_C` suffix convention and are **unverified**:

| Purpose | Files |
|---|---|
| Demographics, design, weights | `DEMO_C` |
| Examination | `BPX_C`*, `BMX_C` |
| Laboratory | `L25_C` (blood count), `L40_C` (biochemistry), `L10_C` (HbA1c), `L11_C`* (CRP), `L06NB_C`* (folate, B12), `L06COT_C` (cotinine), `L16_C` (urine albumin, creatinine), `L13_C` (total and HDL cholesterol), `L06TFR_C`*, `L40FE_C`* (iron panel, partial), `SSBNP_A`* (NT-proBNP; under the 1999 folder) |
| Questionnaire | `BPQ_C`, `DIQ_C`, `KIQ_U_C`, `MCQ_C`*, `OSQ_C`, `PFQ_C`, `HUQ_C` |
| Prescriptions (section 5.4 only) | `RXQ_RX_C`*, `RXQ_DRUG` |
| Deaths | `NHANES_2003_2004_MORT_2019_PUBLIC.dat` |

About 22 files, tens of megabytes. For 2001–2002 the same list with `_B` names, or the authors' merged file in the upstream repository. NHANES III is a different format (fixed-width files with SAS input statements, other variable names) and needs its own registry.

## 5. What the test would be

The ranker answers: for this risk area, sex and these PC groups, which interventions, in what order. NHANES records what a person's labs were on one day, what prescriptions they showed the interviewer, and whether and of what they later died. So there are four candidate comparisons. Two are honest tests, one is a descriptive audit, and one should not be called a validation.

### 5.1 The clock on a held-out cycle (gate)

- **Prediction:** the LinAge2 age delta computed by our port, with the frozen 1999–2000 parameters, adds to age and sex in predicting all-cause death in 2003–2004 participants aged 40 to 84.
- **Outcome:** `MORTSTAT` with `PERMTH_EXM`, to the end of 2019.
- **Measure:** hazard ratio per year of delta in a Cox model with age and sex (the paper's scale implies about 1.09 per year); gain in concordance over age and sex alone.
- **Counts against us:** an interval for the hazard ratio that includes 1, or no gain in concordance. Then the PC values are not trustworthy in this cycle and 5.2 stops.
- **Weakness:** laboratory methods drift between cycles; the paper itself standardizes against a reference group to limit this. A failure could be drift, the missing iron panel, or the port. A sensitivity run that re-standardizes within the cycle separates the first from the others.
- **What it is worth:** it checks our port on real people it was not fitted to. It is a replication of the clock, already done by the authors on 2001–2002, so it is a precondition, not a result.

### 5.2 The PC-to-cause-of-death table (the main test)

This is the part of the validation that touches the ranker. `atlas_linage2_pc.metta` holds 128 `PCCauseOfDeath` facts, for 28 of its 34 PC groups, over the early and late windows. The ranker reads them to decide whether animal lifespan evidence enters a score, and the same rows supply the mechanisms and diseases that make a route count.

- **Prediction:** for a (PC group, window, cause) the table lists, a higher value of that PC goes with a higher chance of dying of that cause in that window, among participants of that sex; and listed combinations show stronger associations than unlisted ones.
- **Outcome:** death with the matching `UCOD_LEADING` code inside the window (0 to 5 years; 10 years to end of follow-up), other deaths treated as competing events, not as censoring.
- **Measure, per cell:** the coefficient of the PC in the model form the paper describes (logistic regression on all clock PCs), fitted on held-out participants only. Report the share of listed cells with a positive coefficient against the share among unlisted cells of the same sex and window, with a permutation of the "listed" labels for the null.
- **Measure, per participant:** for each person who died, take the PC groups that would be sent for them and ask whether the cause they died of is in the set those rows list. Compare the hit rate with the rate expected from the size of the listed set and from age and sex alone.
- **Counts against us:** listed cells no more often positive than unlisted cells; or the per-participant hit rate no better than the age and sex baseline. Either means the table, as transcribed, does not carry cause-specific information outside the data it was drawn from, and the ranker's relevance filter and its cause-of-death gate rest on nothing measurable.
- **Weaknesses:**
  - *Breadth of the rows.* Of the 56 rows, 11 list no cause, 3 list all eight, and 27 list cardiovascular disease (`pc_groups.json`). A hit is cheap; the baseline comparison is the result, the raw hit rate is not.
  - *Few deaths per cause.* One two-year cycle gives a few thousand adults of 40 to 84 and, per cause other than heart disease and cancer, probably tens of deaths (**unverified expectation**; the first step is to count them). The 0 to 5 year window has fewer still. Many cells will be untestable in 2003–2004 alone.
  - *The late window is cut.* 2003–2004 covers years 10 to 15 of the paper's 10 to 20. NHANES III covers all of it.
  - *Synthetic values.* The public file replaces cause or follow-up time for some records. This biases associations toward zero by an unknown amount. Only the restricted file removes it.
  - *Circularity in 2001–2002* if the table was fitted on both waves (section 1). Use 2003–2004 and NHANES III as the clean cohorts.
  - *Which PCs count as "sent".* Until the ALIS rule is known, the threshold is ours (for example, a positive contribution in the top quarter for the sex), fixed before the death file is opened.
  - *Transcription.* A failure could be the table or ALIS's copy of it. Reading Supplementary Table 5 first removes that ambiguity.
  - *The window labels.* That "early" is 0 to 5 years and "late" 10 to 20 is inferred from the Fig. 2 legend.
- **Not tested by this:** the 313 `PCAssociatedDisease` facts. They could be compared with conditions reported at the examination, but the comorbidity score built from those same answers is an input of the clock, and laboratory-defined conditions are defined by other inputs. A positive result is expected by construction.

### 5.3 Drug use and mortality (not a validation)

The comparison would be: among participants in a risk area, do those whose prescription record shows a top-ranked drug class die less often of that cause than those on a lower-ranked class or on none?

It can be computed. It should not be reported as a test of the ranking, for these reasons:

1. **Confounding by indication.** People take a statin or an antihypertensive because they are at higher risk. Unadjusted, users die more. Adjustment needs exactly the severity information a single examination does not hold.
2. **Healthy-user bias in the other direction.** People who fill and keep taking preventive drugs differ in ways that lower mortality from everything.
3. **Prevalent users.** The record is of drugs in hand on the interview day. People who died early on a drug, or stopped it for side effects, are not there.
4. **One exposure reading, fifteen years of outcome.** A non-user in 2003 may start a statin in 2005. `RXQ_RX_C` has days of use so far (`RXDDAYS`), no dose and no reason for use.
5. **The treatment moves the inputs.** A treated person's LDL, blood pressure or urine albumin is lower because of the drug, so their PC values are post-treatment. The earlier paper shows this for ACE inhibitors and the PC it calls PC4. Stratifying on PC groups conditions on a consequence of the exposure.
6. **The ranker makes no patient-specific claim about approved drugs.** By the read-out rule the PC groups do not reorder an area's approved drugs; they reorder only compounds with no approval for the area (`CONTRACT.md`, "What the layers change, and what they cannot"). The compounds whose rank does depend on the profile (rapamycin, spermidine and the like) are not prescription drugs people in NHANES take. So the part of the ranking that depends on the patient cannot be observed, and the part that can be observed does not depend on the patient.
7. **Dated practice.** 2003–2004 prescribing has no SGLT2 inhibitors and no GLP-1 agonists for these uses.

**What would count against us: nothing we would accept.** A harmful association would be put down to indication, a protective one to healthy users. A comparison with no outcome that changes our mind is not a test. The order of approved drugs is better checked against trials, which is what `eval/TRIAL_OUTCOMES.md` and the backtest already do.

### 5.4 Coverage against recorded prescriptions (audit)

- **Question:** of the cardiovascular, antihypertensive, lipid and diabetes drugs that participants of 40 to 84 were taking (class from `RXQ_DRUG`), which are in the candidate pool of the matching risk area, and where does the ranker put them?
- **Counts against us:** a commonly taken class that is absent from the pool, or ranked below unapproved compounds.
- **What it is:** a check of knowledge-base coverage against United States practice of twenty years ago. It says nothing about whether the order is right, and it agrees with the ranking partly by construction, because approval drives both prescribing and the score. It is cheap once the files are there, and no death record is needed.

### What the data can validate, in one list

| Can | Cannot |
|---|---|
| The clock port on unseen people (5.1) | That a higher-ranked intervention helps more than a lower-ranked one |
| The PC-to-cause-of-death facts the ranker reads (5.2) | That the PC groups pick the right interventions for a person |
| Pool coverage of drugs in real use (5.4) | Anything about compounds nobody in NHANES takes |
| | New disease, as opposed to death: NHANES has one examination and no later diagnoses (`docs/nhanes_integration.md`, section 5) |

## 6. Recommended cohort

1. **Primary: NHANES 2003–2004, ages 40 to 84, age-85 top-code excluded as in the paper.** Outside both of the paper's waves, NT-proBNP and CRP on the training scale, 15 to 17 years of follow-up. Known gaps: the iron panel for men and older women, imputed as the service does for any patient; the blood pressure average recomputed; one questionnaire item renamed. Analysis restricted to participants with stored serum for NT-proBNP is a selected subsample; run it with that file's own weights and unweighted, and report both.
2. **Secondary: NHANES III**, for the late window and for event counts, with NT-proBNP imputed and the two corrections the authors needed (CRP detection limit, bicarbonate). About a week more.
3. **Reference: 2001–2002**, to reproduce the paper's own test figures with our port before trusting anything else. Not a held-out result.
4. **Not recommended: 2005–2018.** No NT-proBNP, a partial iron panel for men, CRP missing or on another assay in part of it, and under 15 years of follow-up.

Accidental deaths: the paper drops them from the cohort, which selects on the outcome. Treat them as a competing event in the main analysis and reproduce the paper's exclusion as a sensitivity run.

Order of work so the result cannot steer the method: write the analysis script and fix thresholds first; build the input table and PC values; open the death file last.

## 7. Threats to validity, in short

| Threat | Affects | Handling |
|---|---|---|
| Table fitted on the same waves | 5.2 on 2001–2002 | use 2003–2004 and NHANES III |
| Laboratory drift between cycles | 5.1, 5.2 | frozen parameters as the main run (that is how a patient is scored); within-cycle standardization as sensitivity |
| Missing inputs imputed at the median | 5.1, 5.2 | report per PC how much of its loading is on imputed inputs; drop PCs dominated by them |
| Few events per cause | 5.2 | count first; pre-set a minimum; pool with NHANES III before giving up on a cause |
| Synthetic cause and follow-up in the public file | 5.2 | state it; the restricted file is the only fix |
| Broad rows make hits cheap | 5.2 | baseline and permutation, never the raw rate |
| Unknown rule for the PC groups ALIS sends | 5.2 per participant | ask; until then fix our own threshold in advance |
| Unchecked transcription of the table | 5.2 | read Supplementary Table 5 |
| Survey design | all | weights, strata and PSU through `nhanes_common.py`; report unweighted beside it |
| Many cells, many tests | 5.2 | one pre-stated summary statistic; per-cell results are descriptive |
| Confounding by indication and the rest of 5.3 | 5.3 | do not run it as a test |

## 8. Effort

For the primary cohort, one person with the repository's tools:

| Step | Days |
|---|---|
| Fetch about 22 files; registry entries; check every variable name with `--inspect` | 1 |
| Obtain PC loadings and Cox weights; project participants; check the projection against the upstream code on the golden cases | 2 |
| Person-level input table for 2003–2004, with the gaps handled as in section 6 | 1 to 2 |
| 5.1 | 1 |
| 5.2, with competing risks, permutation and sensitivity runs | 3 |
| 5.4 | 1 |
| Report generated from code | 1 to 2 |
| **Total** | **10 to 12 working days** |

NHANES III adds about 5 days. Reproducing the paper's 2001–2002 figures adds 1 to 2. The task brief's estimate of 1 to 2 days covers this design pass only.

Risks to the estimate: variable names in files not yet inspected; the size of the NT-proBNP subsample; the event counts, which may end the per-cause analysis for most causes on day 3.

## 9. Decisions and asks before any work

1. **Is a validation of the relevance layer and the clock port, and not of the ranking, worth two weeks?** My view: 5.1 and 5.4 are cheap and useful to us. 5.2 is the only part with a publishable shape, and what it would publish is an out-of-sample test of a table in the LinAge2 paper. That is of more interest to the clock's authors than as evidence for PLN.
2. **Permission to download** the NHANES files (public) and the paper's supplement, or to clone `Rejuve/LinAge2-Python` for the loadings. Earlier work held back from downloading the supplement for want of this.
3. **Where results may live.** The repository's rule is that no NHANES-derived number is committed. A validation report is nothing but such numbers. Either the rule is narrowed to the knowledge-base files, or the report stays outside the repository.
4. **The ALIS rule** for `contributing_pcs` and `total_pc_contributions` (Hedra, or whoever owns the LinAge2 backend).
5. **What Michael meant.** Draft below; not sent.

> Michael, on validating against NHANES participants outside the LinAge2 training set: the death records let us test two things on people the clock never saw. One, that the clock still predicts mortality (2003–2004 is the only later cycle that still has NT-proBNP). Two, that the PC groups go with the causes of death the LinAge2 table assigns them, which is what our ranker uses to decide what is relevant for a patient. They do not let us test the order of interventions: NHANES has one snapshot of prescriptions, users differ from non-users by indication, and the drugs change the labs the PC groups are computed from. Did you have the second test in mind, or a comparison of treated and untreated people? If the latter, which confounders would you accept as handled?

## Sources

- LinAge2 and LinAge papers: PubMed Central full text, retrieved 18 December 2026 through the PubMed tool (identifiers and DOI links in section 1).
- NCHS, Public-Use Linked Mortality Files page, and NHANES documentation pages for `SSBNP_A`, `L06TFR_C`, `L40FE_C`, `L11_C`, `L06NB_C`, `RXQ_RX_C`, `MCQ_C`, `BPX_C`, `FERTIN_D`, `FERTIN_J`, `CRP_D`, `HSCRP_I` (under `https://wwwn.cdc.gov/Nchs/Data/Nhanes/Public/<year>/DataFiles/`), read 18 December 2026. The `MCQ_C` page was read in full only for its first part; the item list comes from that part and the table of contents.
- Repository: `data/linage2/linage2_model.json` (input list, training sizes, weight ranks), `data/atlas/pc_groups.json` (row counts and breadth), `atlas_linage2_pc.metta` (fact counts, by `grep -c`), `nhanes_common.py` (cause codes), `docs/atlas_pln/CONTRACT.md`, `docs/nhanes_integration.md`, `docs/linage2_integration.md`.
- `chatbot-ALIS` local checkout, branch `feature/pln-ranking-bridge` at `190d81d`, for where the PC groups come from.
