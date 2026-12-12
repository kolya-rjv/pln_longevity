# Trial outcomes drawn from the registry by one rule

Item D1 of the action points of 11 Dec 2026. This page has two parts. **Part 1 is the rule**, written and committed on 12 Dec 2026 before any trial was screened. Part 2 (the draw, the screening counts, the set and the agreement between readers) is added after it by later commits. A change to Part 1 after its first commit is listed under "Changes to the rule" at the end of Part 1 with its reason; the text is not edited silently.

## Why

The backtest (`BACKTEST_REPORT.md`) hides a compound's direct human result, derives the answer from the routes that are left, and compares. It could not tell the truth-value rule sets apart, because the outcomes it has to compare against are not a fair sample: 150 benefits with a route against 7 null or harm results, 618 of the 730 benefit labels are approvals that cite no outcome study, and 5 of the 7 negatives were entered because a route had already flagged the compound. The benefits and the failures came into the knowledge base by different doors.

This page draws both from one door: a registry search that knows nothing about our routes, followed by a reading rule that is the same for a trial that succeeded and a trial that failed.

# Part 1. The rule

## What had been looked at when this was written

Counts and trial ids only. To size the job, the registry was asked how many trials match the draw below for each compound (1,989 distinct trials for the cardiovascular scope, 4,105 trial-compound pairs). No trial's title, condition, outcome or result was fetched or read, and no term or criterion below was chosen by looking at which trials it returns. The candidate negatives that `BACKTEST_REPORT.md` lists from the repository's own notes play no part: a trial enters only through the draw.

## The universe

Both lists are read from the knowledge base, not written here.

- **Compounds:** every compound in a candidate pool of the atlas (`CandidateFor`), 382 today. The names a compound is searched by are those of `data/atlas/compound_names.json`.
- **Disease areas:** every atlas disease with a candidate pool, 36 today. The terms an area is searched by are its `trial_condition` and `alis_mesh_headings` in `data/atlas/risk_areas.json`.
- A compound is crossed with every area, not only with the areas whose pool holds it.

## The draw

Source: ClinicalTrials.gov, API version 2 (`https://clinicaltrials.gov/api/v2/studies`). This session has a registry connector, and it wraps the same API. The draw is made against the public API directly because it has to be a stored snapshot that a script counts and checks, and because the label needs the posted results section; the connector is used afterwards to spot-check records against the snapshot. The requests carry compound names, condition terms and registry ids, and nothing else.

One search per compound and scope, all conditions joined by AND:

| Condition | Registry expression |
| --- | --- |
| The compound is an intervention | `query.intr`: the compound's `names` and `salt_form_names` from the name table, the knowledge-base symbol itself left out, each quoted and joined by OR. A name is used only if it is made of letters, digits, spaces, dots and hyphens (the table also holds chemical formulae the registry cannot parse). Names go 20 to a request and the results are united. The registry adds its own synonyms. |
| Interventional and randomised | `AREA[StudyType]INTERVENTIONAL AND AREA[DesignAllocation]RANDOMIZED` |
| Phase 3 or 2/3 | `AREA[Phase]PHASE3` (a phase 2/3 trial carries both phases) |
| Completed or terminated | `filter.overallStatus=COMPLETED,TERMINATED` |
| Results posted or a publication linked | `AREA[HasResults]true OR AREA[ReferenceType]RESULT OR AREA[ReferenceType]DERIVED` (a reference of type `BACKGROUND` does not count) |
| In scope | `AREA[ConditionSearch](terms) OR AREA[OutcomeSearch](terms)`, the terms being those of the scope's areas, each quoted |

The scope condition exists only to keep the number of trials readable. It asks whether the registry's own search finds one of the area terms among a trial's conditions or outcome measures. It is deliberately loose: whether the primary outcome really is a clinical outcome of an atlas area is decided by reading, below.

Scopes, in the order they are drawn:

1. **Cardiovascular:** CardiovascularDisease, CoronaryHeartDisease, AcuteMyocardialInfarction, Angina, CongestiveHeartFailure, PeripheralArterialDisease, Stroke, Hypertension, Hypercholesterolemia, Hyperlipidemia.
2. **Metabolic and kidney:** DiabetesMellitus, DiabeticComplications, DiabeticPeripheralNeuropathy, DiabeticRetinopathy, DiabeticFootUlcer, Obesity, ChronicKidneyDisease.
3. **Cognition:** CognitiveImpairment, AlzheimersDisease.
4. **Bone and falls:** Osteoporosis, Fracture, HipFracture, SpineFracture, WristFracture, Falls.
5. **Lung:** ChronicLungDisease, Asthma, Emphysema, ChronicBronchitis, Pneumonia.
6. **The rest:** Arthritis, Anemia, ThyroidDisease, VisualImpairment, ChronicLiverDisease, Cancer.

A scope is drawn and screened whole or not at all; nothing inside a scope is sampled. Scope 1 is done first. Whether a further scope is started depends on the budget that is left and on nothing in the results. A trial whose primary outcome belongs to an area of a scope that has not been drawn is set aside and counted, because that area has not had its own draw.

## Screening

Every drawn trial is read by a model. No regular expression reads a title, an arm or an outcome. Each trial gets exactly one decision, and an excluded trial gets the first reason that applies, in this order:

| Code | A trial is excluded when |
| --- | --- |
| `no_compound_test` | No comparison in the trial isolates a compound the draw matched. The compound has to be given to one group and withheld from a comparison group that is otherwise treated the same: placebo, no treatment, or usual care without the compound. Excluded: the compound is only background therapy or only the comparator; it is compared with another active drug or with another dose or schedule of itself; it is tested only inside a combination against a comparator that lacks more than the compound; the name matched something else (another substance, a device, a procedure). A factorial trial counts for each factor it isolates. |
| `not_clinical` | No primary outcome is a clinical outcome. Clinical: death; a diagnosed event (myocardial infarction, stroke, hospital admission, revascularisation, fracture, amputation, exacerbation); a new diagnosis, recurrence or clinical progression of a disease; or the patient's clinical state in the disease, assessed by an accepted clinical scale or by symptoms (disability after a stroke, angina attacks, cognition and function in dementia, remission by clinical criteria). Not clinical: a laboratory value, an imaging finding, a physiological or body measurement (blood pressure, lipids, HbA1c, weight, bone density, ejection fraction, lung function, infarct size), a measured performance test (treadmill time, walking distance), pharmacokinetics, safety or tolerability as such, adherence, cost. A disease that is defined by a measurement (hypertension, hypercholesterolaemia, obesity, osteoporosis, anaemia) counts only through a diagnosed event: its onset as a diagnosis, or an event it leads to. |
| `no_atlas_area` | The primary outcome is clinical but belongs to none of the 36 areas (for example pain after surgery, an infection outside the lung areas, response of a cancer to treatment, death from any cause in people who are not defined by an atlas disease). |
| `other_scope` | The primary outcome belongs to an area of a scope not drawn (see above). |
| `no_result_readable` | The trial passes the criteria above but its result on the primary outcome cannot be read from the sources named under "The label" (listed as **unread**, not labelled). |

The area of a primary outcome is the most specific atlas area that covers the whole outcome:

- A composite of cardiovascular events from more than one of the coronary, cerebrovascular, heart-failure and peripheral beds (the usual "major adverse cardiovascular events") is CardiovascularDisease.
- Coronary events as a group are CoronaryHeartDisease; myocardial infarction alone is AcuteMyocardialInfarction; angina symptoms are Angina; heart-failure events (admission for or death from heart failure, alone or together with cardiovascular death in people who have heart failure) are CongestiveHeartFailure; stroke (first, recurrent, or disability after one) is Stroke; limb events and claudication symptoms are PeripheralArterialDisease.
- Death from any cause as the primary outcome takes the area of the disease that defines the trial's population (a heart-failure trial with death as its primary outcome is CongestiveHeartFailure). In a population not defined by an atlas disease it is `no_atlas_area`.
- The same pattern holds outside the cardiovascular areas: the event or clinical state the outcome names decides, and the most specific area is taken.

Two stages, because 1,989 trials cannot each be read in full twice:

1. **First pass, one reader.** From the registry record's title, conditions, arms, interventions and primary outcome measures, the reader either drops the trial with `no_compound_test`, `not_clinical`, `no_atlas_area` or `other_scope`, or keeps it. In doubt the trial is kept. The first pass never sees a result.
2. **Check of the first pass.** A seeded random 10% of the dropped trials, and at least 100, is read by a second reader who does not see the first decision. The share on which the two agree is reported. Every trial the second reader would keep goes on to the full reading. If more than 5% of the sampled drops end up in the set, every dropped trial is read a second time.
3. **Full reading, two readers.** Every kept trial is read by two readers who do not see each other's answers. Each applies all the criteria again on the full record and, for a trial that passes, reads the label.

## The label

From the **primary outcome only**, and only from these sources: the results posted in the registry record (the outcome's values per group and its statistical analysis), and the PubMed abstracts of the publications the registry links to the trial as `RESULT` or `DERIVED`. Nothing is taken from memory of a trial, from a title alone, from a full text, or from a press release. The sentence or the posted analysis the label rests on is kept with it, with its source.

| Label | When |
| --- | --- |
| **benefit** | The source reports the compound's group as significantly better than the comparison group on the primary outcome: it says so in words, or gives a p-value below the trial's stated threshold (0.05 two-sided when none is stated), or an interval that excludes no difference, in the treatment's favour. |
| **null** | The source reports no significant difference on the primary outcome. This includes a trial that showed non-inferiority without superiority, and a trial stopped early for futility. |
| **harm** | The source reports the compound's group as significantly worse on the primary outcome, or the trial was stopped early because the compound's group was being harmed. |
| **unread** | None of the above can be read: the results are posted without an analysis and no linked abstract reports the comparison, or the trial was terminated without a result on the primary outcome. An unread trial is listed and is not a unit. |

Fixed choices, so that no result decides how it is read:

- The reader does not compute a test. Counts per group with no stated comparison are not a label.
- Several primary outcomes: each one that is clinical and maps to an atlas area gives a record for that area. If two map to the same area, the first one listed in the registry is used.
- Several doses of the compound against one comparison group: the pooled comparison if the source gives one, otherwise the highest dose.
- The primary outcome is the one registered. If a publication names a different primary outcome, the registered one is read and the difference is noted.
- A secondary outcome, a subgroup or a later follow-up never changes a label.

## From a trial to backtest units

A record is one (trial, compound, area) with its label. Each record is one unit of the backtest, named `compound|disease|NCT id`. A (compound, disease) pair with several trials therefore gives several units, which is intended: the trials are separate outcomes. They share one prediction, so the interval is computed over whole compounds, as it already is.

Each unit is held out the way the existing ones are: the compound's direct links to the disease and its subtypes and its human nulls there are hidden, together with every other link that rests on one of the same studies. For a registry unit the trial's own identifiers (its NCT id and every PMID the registry links to it as `RESULT` or `DERIVED`) are added to those studies, so a link the knowledge base rests on the same trial is removed as well. Nothing is added to the knowledge base: no `.metta` file changes, and the registry label is never visible to the ranker.

A compound outside the pool of the unit's disease cannot be ranked by a plain request. It is ranked by an audit request, which is how the ranker scores a knowledge-base compound outside an area's pool, with outside lookups switched off. For a compound inside the pool the two requests give the same answer. The report gives the figures with and without these units.

## Already in the knowledge base

A drawn record is already in the knowledge base when the knowledge base holds a direct human link or a human null from the same compound to the same disease that cites the trial: a PMID the registry links to the trial, the PMID the label was read from, or the trial's NCT id. Then:

- one unit is kept. In the combined analysis it is the knowledge base's unit with the knowledge base's label; in the registry-only analysis it is the registry record with the registry label;
- whether the two labels agree is recorded, and every disagreement is listed.

The same trial filed in the knowledge base under another disease is not the same unit. Both stay, and the pair is listed.

## Reading twice

- The readers are subagents on a cheaper model, each given the same written guide and a kit that shows a trial's record and abstracts. A reader of the full stage does not see the other reader's answers or the first-pass decision's reasons.
- Reported: on how many trials the two readers agree about inclusion; among the records both include, on how many they agree about the area and about the label; and the same after adjudication.
- Every difference is adjudicated by the main session from the quoted source text, never from memory. A reader's file is not edited; the adjudicated value is stored beside both readings.
- A script checks what can be checked without reading: that every quoted sentence is in the source it names, that every drawn trial has exactly one decision, and that the counts on this page are those of the data file.

## What is reported

The class balance first, then per rule set the AUC of the route-only score (benefit against null and harm, among units that keep a route after the hold-out) with a 95% interval over 2,000 resamples of whole compounds, exactly as `BACKTEST_REPORT.md` computes it, for three sets:

1. the knowledge base's own units, as before;
2. the registry-drawn units alone;
3. both together, one unit per record that is in both.

Decided now, before any result:

- A rule set **separates** benefit from null and harm when its interval lies wholly above 0.5.
- Two rule sets are **told apart** when the interval of the difference between their AUCs, over the same resamples, excludes 0.
- Also reported for the registry-drawn set: the figures at pair level (one unit per compound and disease; a pair whose trials disagree is mixed and left out, the rule the knowledge base's own units follow), and the figures without the units ranked by an audit request.
- The target is 40 null or harm results that keep a route. The number reached is stated whatever it is.
- No number of the ranker, no bin and no rule above is changed after results are seen. A figure that looks bad is reported as it is.

## Known limits of the rule, stated in advance

- The registry holds few trials finished before about 2000, and a publication is linked only when the sponsor or PubMed linked it. Older landmark trials are missed, successes and failures alike.
- Phase 4 and unphased trials are outside the draw, and many academic outcome trials are registered that way.
- Trials against an active comparator are excluded, because "no better than an effective drug" is not "no effect". That removes some well-known results on both sides.
- The scope condition depends on the registry's search over conditions and outcome text.
- Reading from abstracts and posted analyses means a result reported only in a full text is unread.
- A trial is run because someone expected the compound to work, usually from the same biomarker or mechanism our routes use. The draw is independent of our routes, but the world's choice of what to test is not.

## Changes to the rule

1. **12 Dec 2026, after the draw and before the first pass** (four records had been printed to check the batch format; none had been screened). Which area an outcome belongs to is decided by the area's own definition in the knowledge base: the MeSH descriptor set of `data/atlas/risk_areas.json`. The bullets under "Screening" are examples of that definition, not a narrower list. For the cardiovascular scope this means CardiovascularDisease is every disease of the heart and blood vessels except the cerebrovascular ones, so atrial fibrillation, venous thromboembolism, pulmonary embolism, aortic disease, pulmonary hypertension and pre-eclampsia are in it when no more specific area covers the outcome; Hypertension is systemic hypertension only; Stroke is stroke of either kind. Reason: the areas are to be listed from the knowledge base, and the first draft of the reading guide had narrowed them by hand.
2. **12 Dec 2026, after the first pass and before the full reading.** Four points the first-pass readers reported as unclear. The first pass shows no result. When these were written, three records had been printed with their results to check the format of the reading kit; none of the four points changes how those three are read.
   - *The area of a composite outcome.* Death (from any cause, or cardiovascular) is neutral when it is one component among others, and the other components decide; when death is the only component, the disease that defines the population decides, as already stated. If all the named events belong to one specific area, that is the area. If they span more than one cardiovascular area, or are heart-and-vessel disease of another kind, the area is CardiovascularDisease. If they span areas of different scopes (kidney failure and cardiovascular death, say), the area is the one most of the named components belong to, and on a tie the area of the first component named.
   - *No registered primary outcome.* Old records often register none. The primary outcome is then the one a linked abstract names as primary; if no abstract names one, the trial is unread.
   - *What isolates a compound.* Two arms that differ only by the compound count, even when both hold another active drug (X + Y against Y isolates X). Not isolating: an early against a delayed start of the same compound; a treated group that receives one of several drugs at the doctor's choice; a drug-eluting stent or balloon against a bare one, which is a test of the device.
   - *A composite is clinical* if at least one of its components is a clinical event, even when it also counts findings on imaging.
