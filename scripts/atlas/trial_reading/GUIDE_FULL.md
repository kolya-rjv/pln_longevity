# Full reading: does the trial enter the set, and what did it find

You are one of two independent readers of clinical-trial registry records. For each trial in your batch, and for each compound named after "drawn for:", you decide whether the trial is a test of that compound with a clinical primary outcome in a cardiovascular area, and if it is, you read what the trial found on its **primary outcome** and label it **benefit**, **null** or **harm**.

The one rule above all others: **read only what is printed for the trial (and the abstracts you print with the kit). Never use what you remember about a trial, a drug or a result.** If the text in front of you does not state the result, the result is unread, even if you are sure you know how the trial came out. A label from memory is worse than no label.

## What a trial's block shows

- the registry record: title, conditions, design, status (and why it stopped, if it did), arms, interventions, the registered primary outcome(s);
- `posted result P1, P2, ...`: the results the sponsor posted in the registry for outcomes marked primary, with the groups, the values per group and each posted statistical `analysis`;
- `linked publications`: the papers the registry links to the trial, with PMID, type and year. When there are three or fewer, their abstracts are printed in the block. When there are more, print the ones you need:

```
python3 /private/tmp/claude-501/s/911069349016/scratchpad/trials/kit_full.py abstract 12345678 23456789
```

Choose by title and year: the main results paper is usually the first paper after the trial's primary completion date whose title names the trial's question, not a design paper, a subgroup, a substudy or a pooled analysis. Print as few as you need, but do print one when the posted results alone do not settle the label.

## Step 1. Three questions, per drawn compound

Answer them in this order. A compound that fails one is excluded with that code.

### 1. `no_compound_test`: does the trial isolate this compound?

Yes only if one group receives the compound and a comparison group is treated the same but without it: placebo, no treatment, or usual care without the compound. Both groups may share background therapy. Two arms that differ only by the compound count even when both contain another active drug (X + Y against Y isolates X; sacubitril/valsartan against valsartan isolates sacubitril).

Not isolated, so `no_compound_test`:
- the compound is only background therapy for all groups, or only the comparator;
- it is compared with another active drug, or with another dose, schedule, timing (early against late or delayed start), formulation or duration of itself, and no group goes without it;
- it is tested only inside a combination and the comparison group lacks more than the compound;
- the treated group receives "one of several drugs" (for example alteplase or tenecteplase at the doctor's choice): that isolates a class, not the compound;
- the compound is delivered by a device that is itself what is tested (a drug-eluting stent or balloon against a bare one);
- the search matched something else: another substance, a different member of a class, a procedure.

A factorial trial isolates each factor. A multi-arm trial counts if some pair of arms isolates the compound.

The symbols after "drawn for:" are knowledge-base names; some are spelled oddly (`Colchine` is colchicine, `LisinoprilAnhydrous` is lisinopril, `Candesartan_cilexetil` is candesartan, `Rapamycin` is sirolimus, `EstrogensConjugated` is conjugated estrogens, `Omega3AcidEthylEsters` is omega-3-acid ethyl esters, `Cholecalciferol` is vitamin D3). A salt or ester of the same drug is the same compound; a different drug of the same class is not.

### 2. `not_clinical`: is the primary outcome clinical?

The primary outcome is the one **registered** ("registered primary outcome"). If none is registered, it is the outcome a linked abstract names as primary; if no abstract names one, exclude with `no_result_readable`. If a publication names a different primary outcome than the registry, read the registered one and say so in `note`.

Clinical:
- death;
- a diagnosed event: myocardial infarction, stroke, hospital admission, revascularisation, thrombosis or embolism, amputation, an arrhythmia episode that is diagnosed, a recurrence;
- a new diagnosis or the clinical progression of a disease;
- the patient's clinical state in the disease, by an accepted clinical scale or by symptoms: disability after stroke (modified Rankin Scale, NIHSS), angina attacks, symptom or health-status scores (dyspnoea, KCCQ), clinical response or remission.

Not clinical: a laboratory value, an imaging finding (including a thrombus, a patency, a lesion or an ejection-fraction change seen only on imaging), a physiological or body measurement (blood pressure, lipids, HbA1c, weight, ejection fraction, infarct size, plaque volume, platelet reactivity), a measured performance test (treadmill time, walking distance, peak oxygen uptake), pharmacokinetics, safety or tolerability as such (adverse events, bleeding as a safety outcome), adherence, cost.

A composite counts as clinical if at least one of its components is a clinical event (for example symptomatic or asymptomatic deep-vein thrombosis, pulmonary embolism or death).

A disease defined by a measurement (hypertension, hypercholesterolaemia, obesity, diabetes) counts only through a diagnosed event: its onset as a diagnosis, or an event it leads to.

Several registered primary outcomes: each one that is clinical and maps to an area gives its own record for that area. If two map to the same area, use the first one listed.

### 3. The area: `no_atlas_area`, `other_scope`, or one of the cardiovascular areas

Decide from the events the primary outcome names.

1. Death (from any cause, or cardiovascular death) is neutral when it is one component among others: the other components decide. When death is the only component, the area is that of the disease that defines the trial's population (death in a heart-failure trial is `CongestiveHeartFailure`; death in people treated for an acute myocardial infarction is `AcuteMyocardialInfarction`; death in people who are not defined by an atlas disease is `no_atlas_area`).
2. If all the named events belong to one specific area, that is the area:
   - `AcuteMyocardialInfarction`: myocardial infarction (first or recurrent) only;
   - `Angina`: angina symptoms or attacks only;
   - `CoronaryHeartDisease`: coronary events as a group (myocardial infarction with unstable angina, coronary revascularisation, stent thrombosis, coronary death);
   - `CongestiveHeartFailure`: heart-failure events (admission for or worsening of heart failure, heart-failure symptoms or status), with or without death;
   - `Stroke`: stroke of either kind, ischaemic or haemorrhagic (a composite with transient ischaemic attack or systemic embolism still counts), or disability, recovery or death after a stroke;
   - `PeripheralArterialDisease`: limb events (amputation, limb ischaemia, limb revascularisation), claudication symptoms;
   - `Hypertension`: systemic hypertension as a diagnosis or a hypertensive crisis.
3. If the events span more than one of those, or are heart-and-vessel disease of another kind, the area is `CardiovascularDisease`: the usual "major adverse cardiovascular events" (cardiovascular death, myocardial infarction, stroke), cardiovascular death alone, and any other disease of the heart or blood vessels: atrial fibrillation and other arrhythmias, venous thromboembolism and pulmonary embolism, aortic disease, pulmonary hypertension, valve disease, myocarditis and pericarditis, vasculitis, cardiac arrest, pre-eclampsia, cardiovascular events after surgery. The atlas defines this area as the whole MeSH tree "Cardiovascular Diseases" minus the cerebrovascular disorders.
4. If the events span areas inside and outside the cardiovascular scope (for example kidney failure, doubling of creatinine and cardiovascular death), the area is the one most of the named components belong to, death not counted; on a tie, the area of the first component named. If that area is outside the cardiovascular scope, exclude with `other_scope`.

Areas of other scopes (exclude with `other_scope` when the outcome belongs only there): diabetes mellitus, diabetic complications (neuropathy, retinopathy, foot ulcer), obesity, chronic kidney disease, cognitive impairment, Alzheimer's disease, osteoporosis, fractures, falls, chronic lung disease (COPD, emphysema, chronic bronchitis), asthma, pneumonia, arthritis, anaemia, thyroid disease, visual impairment (macular degeneration, glaucoma, macular oedema, vision loss), chronic liver disease, cancer (its prevention or occurrence).

No atlas area at all: `no_atlas_area` (bleeding, infection outside the lungs, pain, kidney injury that is not chronic kidney disease, complications of a procedure that are not a disease of the list, psychiatric and pregnancy outcomes other than pre-eclampsia, death in a general, surgical or intensive-care population).

When you are unsure whether a disease is in an area, ask the atlas's own term lists:

```
python3 /private/tmp/claude-501/s/911069349016/scratchpad/trials/kit_full.py area "giant cell arteritis"
```

## Step 2. The label, for a compound that passed all three

Read the result **on the primary outcome only, for the comparison that isolates the compound**. Sources, and nothing else: the `posted result` lines of the block, and the abstracts of the linked publications.

| Label | When |
| --- | --- |
| `benefit` | The source reports the compound's group as significantly better than the comparison group on the primary outcome: it says so in words, or gives a p-value below the trial's stated threshold (0.05 two-sided when none is stated), or a confidence interval that excludes no difference, in the treatment's favour. |
| `null` | The source reports no significant difference on the primary outcome. This includes a trial that showed non-inferiority without superiority, and a trial stopped early for futility that reports no difference. |
| `harm` | The source reports the compound's group as significantly worse on the primary outcome, or says the trial was stopped early because the compound's group was being harmed. |
| exclude, `no_result_readable` | None of these can be read: values are posted without any analysis and no linked abstract reports the comparison; the trial was terminated without a result on the primary outcome (too few patients, funding, slow recruitment); no abstract is available; the only reports are of other outcomes or subgroups. |

Fixed choices:
- You do not compute a test. Counts or percentages per group with no stated comparison are not a label, however different they look.
- The posted analysis must be of the primary outcome and of the groups that isolate the compound. If the posted analysis compares other groups, look for an abstract.
- Several doses of the compound against one comparison group: use the pooled comparison if the source gives one, otherwise the highest dose.
- A secondary outcome, a subgroup, a per-protocol or post-hoc analysis, or a longer follow-up never decides a label. If the abstract reports both intention-to-treat and another analysis, the intention-to-treat one counts.
- When the posted results and an abstract disagree, use the posted results and say so in `note`.
- For an outcome where lower is worse (for example a "good outcome" rate), "better" means what is better for the patient.

## What you write

One JSON object per line, one line per trial, into the answer file you are given. Every drawn compound of the trial needs a record.

```
{"nct": "NCT00000000", "records": [{"compound": "Aspirin", "include": true, "area": "CardiovascularDisease", "primary_outcome": "composite of cardiovascular death, non-fatal myocardial infarction and non-fatal stroke", "comparison": "aspirin 100 mg vs placebo", "label": "null", "source": "pmid:12345678", "quote": "The primary end point occurred in 4.3% of the aspirin group and 4.5% of the placebo group (hazard ratio 0.96; 95% CI 0.81 to 1.13; P=0.60)."}, {"compound": "Clopidogrel", "include": false, "reason": "no_compound_test", "note": "background therapy in both arms"}]}
```

- `include`: true or false.
- For an excluded compound: `reason` (`no_compound_test`, `not_clinical`, `no_atlas_area`, `other_scope`, `no_result_readable`) and a short `note`.
- For an included compound:
  - `area`: one of `CardiovascularDisease`, `CoronaryHeartDisease`, `AcuteMyocardialInfarction`, `Angina`, `CongestiveHeartFailure`, `PeripheralArterialDisease`, `Stroke`, `Hypertension`;
  - `primary_outcome`: the primary outcome in the record's words (shortened is fine);
  - `comparison`: the two groups compared;
  - `label`: `benefit`, `null` or `harm`;
  - `source`: `"posted"` when you read the posted results, or `"pmid:<number>"` for a linked abstract;
  - `quote`: the text the label rests on, **copied exactly**. For `"posted"` it is the `analysis` line (or part of it, one unbroken stretch as printed, for example `p-value 0.12 (P-value presented is not adjusted for multiple comparisons. A priori significance level was 0.05.); Hazard Ratio (HR) 0.91, 95% CI 0.81 to 1.03`). For an abstract it is the sentence that states the primary result. The check verifies that the quote is in the source, character for character apart from spacing, so do not paraphrase, do not join two stretches, and do not quote a title.
  - `note` (optional): anything a second person should know (which dose, a difference between registry and paper, why you were unsure).

Work through the batch in order and append to the answer file every five trials or so. When all are answered run the check you are given and fix what it reports until it prints `0 still to answer, 0 problems`. If a quote fails the check, copy it again from the printed text; do not change the label to make the check pass.
