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
3. **12 Dec 2026, after the full reading, while its differences were being ruled on, and before the registry-drawn set was run through the backtest.** Three points the rule did not settle. Each was decided from the rule's own wording and the source text of the trials concerned; no route, score or backtest figure of a registry unit had been seen. The rulings that apply them are listed in Part 2.
   - *One trial under two registry numbers.* When two registry records report the same trial (the same compound and area, and the label of both read from the same sentence of the same publication), they are one record. It is kept under the lower NCT number; the other is listed as a second registration, and the hold-out hides the identifiers of both. One such trial was found.
   - *A benefit on the primary outcome in a trial stopped because the compound's group was being harmed.* The label table gives harm for a trial "stopped early because the compound's group was being harmed" and benefit for a significant result on the primary outcome, and does not say which holds when both are true. Harm holds: the early-stopping clause exists for the case where the primary outcome does not show the harm. One trial is affected (colchicine after valve replacement, stopped for strokes).
   - *A reported comparison that pools the compound with another.* When the only comparison a source reports is for two drugs together (drug A or drug B against their placebos), it isolates neither, and the result is unread for each. One trial is affected, for two compounds.

## Decisions on the extent of the draw

- **Only scope 1 (cardiovascular) was drawn.** The rule draws a scope whole or not at all and extends "as budget allows". The cardiovascular scope took one first-pass reading of 1,989 records and two full readings of 291 trials, and the session's allowance was exhausted once on the way. Scope 2 was not started. This was decided on 12 Dec 2026 before the registry-drawn set was run through the backtest, so no result had a say in where the draw stopped.
- The readers' guides and the kits that printed the records for them are in `scripts/atlas/trial_reading/`. Each reader's answers, the first-pass decisions, the check sample and the rulings are in `data/atlas/trial_outcomes.json`, beside the set.

<!-- BEGIN GENERATED: the draw and the set -->
# Part 2. The draw and the set

Generated by `scripts/atlas/trial_outcomes.py render` from `data/atlas/trial_outcomes.json`. Do not edit between the markers by hand.

## What was drawn

- **Scope 1, Cardiovascular**: CardiovascularDisease, CoronaryHeartDisease, AcuteMyocardialInfarction, Angina, CongestiveHeartFailure, PeripheralArterialDisease, Stroke, Hypertension, Hypercholesterolemia, Hyperlipidemia.
- Registry: ClinicalTrials.gov, API version 2.0.5, data of 2026-12-11, retrieved 2026-12-12.
- 382 pool compounds were searched by their names; 263 have at least one trial that meets the draw's conditions.
- 1,989 trials were drawn (1,750 completed, 239 terminated; 1,108 with posted results), which is 4,105 (trial, compound) pairs.
- Not drawn: scope 2 (Metabolic and kidney), scope 3 (Cognition), scope 4 (Bone and falls), scope 5 (Lung), scope 6 (The rest).

## Screening

| stage | trials |
|---|---:|
| drawn | 1,989 |
| dropped at the first pass | 1,699 |
| · `no_compound_test` | 1,134 |
| · `not_clinical` | 455 |
| · `no_atlas_area` | 57 |
| · `other_scope` | 53 |
| kept at the first pass | 290 |
| kept by the check of the drops | 1 |
| read in full by two readers | 291 |
| with at least one record in the set | 205 |

- The first pass kept a trial whenever it was in doubt: 117 of the 290 kept trials carry a stated doubt.
- **Check of the drops.** A seeded sample of 170 of 1,699 (10.0%) dropped trials (seed 71002341286806) was screened again by a reader who saw neither the first decision nor its reason: 169 were dropped again (165 for the same reason) and 1 kept and read in full (NCT00532142). 0 of the sampled drops ended in the set (0.0%). The rule reads every dropped trial a second time when that share is above 5%; it is not, so they were not.

What the full reading excluded, by (trial, compound) pair:

| reason | pairs |
|---|---:|
| `no_compound_test` | 234 |
| `no_result_readable` | 51 |
| `other_scope` | 8 |
| `not_clinical` | 7 |
| `no_atlas_area` | 6 |
| `same_trial` (a second registration of a trial already in the set) | 1 |
| all | 307 |

**Unread.** For 51 pairs the trial tests the compound on a clinical outcome of the scope, and neither the posted results nor a linked abstract gives a result for it that can be read. They are in no figure: NCT00000472 (Alteplase), NCT00000479 (Aspirin), NCT00000488 (Cholestyramine), NCT00000494 (Indomethacin), NCT00000500 (Aspirin), NCT00000503 (Nitroglycerin), NCT00000513 (Atenolol), NCT00000513 (Chlorthalidone), NCT00000514 (Atenolol), NCT00000514 (Chlorthalidone), NCT00000516 (Enalapril), NCT00000542 (Pravastatin), NCT00000559 (Estradiol), NCT00000559 (N_17alphaestradiol), NCT00005007 (Etanercept), NCT00149409 (Omega3AcidEthylEsters), NCT00211146 (EpoetinAlfa), NCT00330772 (Aspirin), NCT00376272 (Valsartan), NCT00461903 (Perindopril), NCT00604006 (Spironolactone), NCT00634309 (Candesartan_cilexetil), NCT00634400 (Candesartan_cilexetil), NCT00634712 (Candesartan_cilexetil), NCT00639743 (Tenecteplase), NCT00680628 (Tenecteplase), NCT00731627 (Simvastatin), NCT00853658 (Enalapril), NCT01259297 (Amlodipine), NCT01259297 (Hydrochlorothiazide), NCT01349491 (Ranolazine), NCT01422317 (Omega3AcidEthylEsters), NCT01857856 (Eplerenone), NCT01985425 (Colchine), NCT02108860 (Abatacept), NCT02177266 (Colchine), NCT02535611 (Memantine_Hydrochloride), NCT02666664 (BempedoicAcid), NCT03018834 (Anakinra), NCT03073018 (Fosinopril), NCT03073018 (Pravastatin), NCT03298802 (Hydrochlorothiazide), NCT03574909 (Aspirin), NCT03600805 (Sarilumab), NCT03796156 (Aspirin), NCT04516941 (Edoxaban), NCT04662684 (Rivaroxaban), NCT05132920 (DexamethasonePhosphoricAcid), NCT05132920 (Dexamethasone_sodium_phosphate), NCT05329090 (Rituximab), NCT06696820 (Evolocumab).

## Two readers

- 291 trials, 521 (trial, compound) pairs, each read by two readers who did not see each other's answers.
- **Inclusion: the readers agree on 515 of 521 (98.8%) pairs.** Both exclude 298 (for the same reason in 293) and both include 217.
- **Area and label: among the 217 pairs both include, the areas are the same in 217 and the label is the same in 217** (220 records, a pair with outcomes in two areas giving two).
- Rulings by the main session, each from the quoted source text: 6 where the readers differ, 4 where both readers were overruled, 1 for a trial registered twice. After them the set is 217 records, 215 exactly as both readers gave them and 2 as a ruling set them.
- The two readers are two runs of the same model on the same guide. They are blind to each other, not independent in the way two people are: the agreement measures how repeatable the reading is, and a mistake the guide invites would be made twice.

| trial | compound | kind | ruling | why |
|---|---|---|---|---|
| NCT00069784 | IcosapentEthyl | readers differ | excluded (`no_compound_test`) | The registry gives the capsule as icosapent ethyl esters 465 mg and doconexent ethyl esters 375 mg against placebo: the comparison group lacks more than icosapent ethyl, so the trial tests the mixture (kept under Omega3AcidEthylEsters), not this compound. |
| NCT00282698 | InsulinHuman | readers differ | excluded (`no_compound_test`) | The abstract (PMID 17310047) says the conventional group was given insulin during surgery when glucose exceeded 200 mg/dL and that both groups had insulin infusions after surgery: two intensities of the same drug, and no group goes without it. |
| NCT00305539 | Adalimumab | readers differ | included, as reader B read it | The registered outcome (patients reaching a corticosteroid dose of 0.1 mg/kg or lower at week 26) is named by the linked paper (PMID 23897775) as the percentage of patients in remission on less than 0.1 mg/kg of prednisone at week 26: the same end point, and remission is a clinical state. Giant cell arteritis is an arteritis, a term of the CardiovascularDisease set. |
| NCT02615262 | DexamethasonePhosphoricAcid | readers differ | excluded (`no_atlas_area`) | The registered composite names, besides death, eight components: myocardial infarction, cardiac arrest and stroke are in cardiovascular areas (3); extracorporeal oxygenation, acute renal failure, prolonged ventilation, seizure and coma are in no atlas area (5). Most of the named components belong to no area. Either reader's label would have been null. |
| NCT02615262 | Dexamethasone_sodium_phosphate | readers differ | excluded (`no_atlas_area`) | The same trial and outcome as DexamethasonePhosphoricAcid: most of the named components of the composite belong to no atlas area. |
| NCT02664649 | Apixaban | readers differ | excluded (`no_compound_test`) | The comparison arm is registered as an active comparator, 'VKA or Antiplatelet therapy': apixaban replaces another antithrombotic drug, so the trial compares it with other active drugs. |
| NCT01259297 | Amlodipine | both readers overruled | excluded (`no_result_readable`) | Both readers took the label from the abstract's hazard ratio 'for 6.8 mm Hg', which the abstract gives for 'hydrochlorothiazide or amlodipine' together. That comparison pools two drugs and isolates neither; no source reports amlodipine against its placebo. |
| NCT01259297 | Hydrochlorothiazide | both readers overruled | excluded (`no_result_readable`) | As for amlodipine in the same trial: the only reported comparison pools hydrochlorothiazide and amlodipine; no source reports hydrochlorothiazide against its placebo. |
| NCT03917914 | Bisoprolol | both readers overruled | excluded (`other_scope`) | The registry says its ten 'primary outcomes' are one composite analysed as a win ratio, and the paper (PMID 41579873) reports only that composite. Of its nine components besides death, two are cardiac admissions, six are COPD or respiratory outcomes and one is lung function: most belong to chronic lung disease, an area of another scope. The sentence both readers quoted does not report the cardiac-admission component. |
| NCT04870424 | Colchine | both readers overruled | included, label harm | The rule labels a trial harm when it was stopped early because the compound's group was being harmed, and the abstract says exactly that. Both readers labelled it benefit from the primary end point (10% against 25%, p = 0.031) and both noted that the harm rule might apply. The early-stopping clause exists for the case where the primary outcome does not show the harm, so it decides here. |
| NCT01580839 | Alteplase | one trial, two registry records | one record, kept under NCT00887328 | NCT00887328 and NCT01580839 are two registrations of one trial: both readers took the label of each from the same sentence of the same paper (PMID 31067369), which reports one trial of 225 patients. One record is kept, under the earlier registration, and the hold-out hides the identifiers of both. |

## The set

217 records from 205 trials: 84 compounds, 114 (compound, disease) pairs. The label was read from a linked abstract in 122 and from posted results in 95.

| disease area | records | benefit | null | harm |
|---|---:|---:|---:|---:|
| CardiovascularDisease | 124 | 44 | 78 | 2 |
| Stroke | 38 | 16 | 22 | 0 |
| CongestiveHeartFailure | 35 | 17 | 18 | 0 |
| CoronaryHeartDisease | 11 | 6 | 5 | 0 |
| AcuteMyocardialInfarction | 6 | 1 | 5 | 0 |
| Angina | 1 | 1 | 0 | 0 |
| Hypertension | 1 | 1 | 0 | 0 |
| PeripheralArterialDisease | 1 | 0 | 1 | 0 |
| all | 217 | 86 | 129 | 2 |

- The records are spread unevenly over compounds: Rivaroxaban 12, Clopidogrel 11, Colchine 11, Tenecteplase 11, Alteplase 10, Aspirin 8, Dapagliflozin 8, Spironolactone 7; 42 compounds have one record.
- 11 trials give more than one record (two compounds of the pool in separate arms, or one drug under two names of the knowledge base).

## What the backtest found

From `backtest_report.json` (made from this file, sha256 `1b908d42d0cc`); the full tables are in `BACKTEST_REPORT.md` under "With the trial outcomes drawn from the registry".

- **Target and reached.** The target was 40 null or harm results that keep a route after the hold-out. Reached: **68** (66 null, 2 harm) from 32 compounds, beside 36 benefit results with a route left. 113 of the 217 units have no route left.
- **Already in the knowledge base.** 15 records are trials the knowledge base already holds for the same compound and disease; the label read here and the knowledge base's own label agree in 14 of 15 (93%): Canagliflozin / CardiovascularDisease / NCT01032629 (read null, knowledge base benefit). 11 times the knowledge base holds the trial under another disease of the compound.
- **Outside the pool.** 70 of the 217 records are of a compound outside the candidate pool of the trial's disease and are ranked by an audit request.

AUC of the route-only score, benefit against null and harm, units with a route left (95% interval; benefit / null or harm units):

| rule set | the knowledge base's own units | the registry-drawn units alone | both together |
|---|---|---|---|
| `legacy` | 0.45 (0.24 to 0.70; 150 / 7) | 0.58 (0.45 to 0.72; 36 / 68) | 0.60 (0.47 to 0.68; 181 / 72) |
| `libpln` | 0.46 (0.24 to 0.72; 150 / 7) | 0.58 (0.45 to 0.72; 36 / 68) | 0.60 (0.47 to 0.68; 181 / 72) |
| `uptake_v1` | 0.46 (0.25 to 0.70; 150 / 7) | 0.58 (0.44 to 0.72; 36 / 68) | 0.60 (0.48 to 0.68; 181 / 72) |
| `uptake_v1 (upper end)` | 0.50 (0.28 to 0.78; 150 / 7) | 0.59 (0.45 to 0.72; 36 / 68) | 0.59 (0.45 to 0.69; 181 / 72) |
| `beta_variance k=800` | 0.54 (0.30 to 0.80; 150 / 7) | 0.57 (0.43 to 0.71; 36 / 68) | 0.55 (0.41 to 0.68; 181 / 72) |
| `beta_variance k=1` | 0.54 (0.33 to 0.77; 150 / 7) | 0.55 (0.41 to 0.69; 36 / 68) | 0.53 (0.39 to 0.66; 181 / 72) |
| `sampled k=800` | 0.54 (0.29 to 0.80; 150 / 7) | 0.57 (0.44 to 0.70; 36 / 68) | 0.55 (0.40 to 0.67; 181 / 72) |

- On the knowledge base's own units: no rule set separates benefit from null and harm (every interval includes 0.5); 12 of 21 pairs of rule sets are told apart: `legacy` below `uptake_v1 (upper end)` by 0.048; `legacy` below `beta_variance k=800` by 0.082; `legacy` below `beta_variance k=1` by 0.086; `legacy` below `sampled k=800` by 0.082; `libpln` below `uptake_v1 (upper end)` by 0.039; `libpln` below `beta_variance k=800` by 0.073; `libpln` below `beta_variance k=1` by 0.077; `libpln` below `sampled k=800` by 0.073; `uptake_v1` below `uptake_v1 (upper end)` by 0.043; `uptake_v1` below `beta_variance k=800` by 0.077; `uptake_v1` below `beta_variance k=1` by 0.081; `uptake_v1` below `sampled k=800` by 0.077.
- On the registry-drawn units alone: no rule set separates benefit from null and harm (every interval includes 0.5); no two rule sets are told apart (each of the 21 intervals of a difference includes 0).
- On both together: no rule set separates benefit from null and harm (every interval includes 0.5); no two rule sets are told apart (each of the 21 intervals of a difference includes 0).
- Of the 12 pairs of rule sets that the knowledge base's own units tell apart, 0 are told apart on the registry-drawn units, and in 3 the difference has the same sign there: those differences rest on the knowledge base's own few null or harm units and are not a ranking of the rule sets.

<!-- END GENERATED -->

## Notes on Part 2, written by hand

### A spot check through another client

Three trials of the set were picked by a seeded draw (seed 20261212 over the sorted NCT ids of the set: NCT00760435, NCT00809965, NCT00887328) and fetched again on 12 Dec 2026 through the ClinicalTrials.gov connector of the workspace, a client that shares no code with `trial_outcomes.py`. Status, phase, enrolment, arms, registered primary outcome and whether results are posted are the same as in the snapshot for all three. The connector does not return the posted analyses, so the quoted figures were not compared this way; `check` compares every quoted sentence with the stored source (663 quotes of the set and of both readers, all found).

### The one label that differs from the knowledge base's

Canagliflozin and cardiovascular disease. The knowledge base records a benefit from PMID 28605608, which is the planned joint analysis of two trials (CANVAS and CANVAS-R). The registry record NCT01032629 is CANVAS alone, and its posted analysis of the primary outcome is a hazard ratio of 0.88 with a 95% interval of 0.75 to 1.03 (p = 0.112): null by the rule. Each label is right about what it read. In the combined set the unit keeps the knowledge base's label, as the rule says.

### Records another reading could have labelled otherwise

Kept as both readers gave them; each reader flagged them as borderline.

- NCT02084069, atorvastatin, benefit: the abstract's unadjusted comparison has P = .050 and the adjusted one P = .006; the sentence kept is the adjusted one, which the authors rest their conclusion on.
- NCT02369653, apixaban, benefit: the posted analysis gives p = 0.0403, the publication p = 0.080. The rule reads the posted results first.
- NCT01720446, semaglutide, benefit: the trial was designed for non-inferiority; the posted superiority analysis (hazard ratio 0.74, 0.58 to 0.95) is marked post hoc in the registry.
- NCT00182039, metoprolol, benefit on the primary composite, although the same abstract reports more deaths and strokes with metoprolol as secondary outcomes. The rule reads the primary outcome only.

### What limits the set

- **A null trial is not a compound that does not work.** The label is whether one trial reached significance on its primary outcome. Trials stopped for slow recruitment or lost funding are null by the rule, and so is a trial of a drug that works elsewhere, tested in a population where it adds nothing. Aspirin has seven null results and one harm here, all from trials registered after 2000; the trials that established it are older than the registry.
- **One compound, many trials, one score.** The route-only score is a property of the compound and the disease, and it is the same for every trial of that pair. Where a compound's trials went both ways (colchicine, clopidogrel, dapagliflozin) no score can be right about all of them. The comparison is therefore about 39 compounds, not 104 results, and the intervals resample compounds for that reason.
- **Half the set has no route.** Once a trial's result is hidden, 113 of the 217 records have nothing left for the ranker to score. They are in no figure but the one that counts them as 0.
- **The comparison group.** "Usual care" or "standard therapy" was accepted as a comparison that isolates the compound when the arms differed only by it. In a few trials the usual care included other active drugs at the doctor's choice (for instance NCT06196320, where a third of the comparison group received alteplase).
- **Two names, one drug.** A trial drawn under two symbols of the knowledge base for one drug gives two records (fenofibrate and fenofibric acid in NCT00000620; two prednisolone symbols in NCT00810849). The resampling treats them as two compounds.
- **Two readers, one model.** Stated under "Two readers" above.
- **One scope.** Cardiovascular only. Nothing here says how the routes do for metabolic, cognitive, bone, lung or cancer outcomes.

