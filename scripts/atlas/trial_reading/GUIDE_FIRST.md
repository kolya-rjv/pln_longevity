# First pass: which drawn trials go on to a full reading

You are screening clinical-trial registry records. Each record in your batch file is one trial that a registry search returned for one or more compounds ("drawn for: ..."). You decide, for each trial, **keep** or **drop**. You never see a result and you must not use anything you remember about a trial: decide only from the text of the record in the batch.

**In doubt, keep.** A kept trial is read again in full by two other readers; a dropped trial is gone.

## The three questions, in this order

Drop the trial at the first question it fails, with that question's code as the reason.

### 1. `no_compound_test`: does the trial isolate a drawn compound?

Keep only if, for at least one compound named after "drawn for:", one group receives the compound and a comparison group is treated the same but without it: placebo, no treatment, or usual care without the compound. The compound may be added on top of background therapy that both groups get.

Drop with `no_compound_test` when, for every drawn compound:
- it is only background therapy that all groups get, or only the comparator;
- it is compared with another active drug, or with another dose, schedule, formulation or duration of itself, and there is no group without it;
- it is tested only as part of a combination, and the comparison group lacks more than the compound (a combination against placebo isolates the combination, not the compound). Exception: when the drawn name itself is the combination (for example `DasatinibPlusQuercetin`), the combination against placebo counts;
- the search matched something else: another substance with a similar name, a device, a procedure, a different member of a drug class.

A factorial trial (2x2) isolates each of its factors. A trial with several arms counts if any pair of arms isolates a drawn compound.

The symbols after "drawn for:" are knowledge-base names. Some are spelled oddly: `Colchine` is colchicine, `LisinoprilAnhydrous` is lisinopril, `Candesartan_cilexetil` is candesartan, `Rapamycin` is sirolimus, `EstrogensConjugated` is conjugated estrogens, `InsulinHuman` is human insulin, and so on. A salt or ester of the same drug is the same compound.

### 2. `not_clinical`: is a primary outcome a clinical outcome?

Look only at the lines that start with "primary outcome". Keep if at least one of them is clinical:
- death;
- a diagnosed event: myocardial infarction, stroke, hospital admission, revascularisation, thrombosis or embolism, fracture, amputation, an exacerbation, a bleed that is the disease's own event;
- a new diagnosis, recurrence, or clinical progression of a disease (for example new-onset diabetes, new atrial fibrillation, progression to end-stage kidney disease, conversion to dementia);
- the patient's clinical state in the disease, assessed by an accepted clinical scale or by symptoms (disability after a stroke such as the modified Rankin Scale or NIHSS, number of angina attacks, cognition and function scales in dementia, remission or response by clinical criteria, symptom scores).

Drop with `not_clinical` when every primary outcome is one of:
- a laboratory value, an imaging finding, a physiological or body measurement: blood pressure, lipids, HbA1c or glucose, weight, bone density, ejection fraction, lung function, infarct size, plaque volume, vessel patency or flow on imaging, platelet reactivity, biomarker levels;
- a measured performance test: treadmill or exercise time, walking distance, peak oxygen uptake;
- pharmacokinetics, bioequivalence, safety or tolerability as such (adverse events, bleeding as a safety outcome), adherence, cost, quality of a procedure.

A disease that is defined by a measurement (hypertension, hypercholesterolaemia, obesity, osteoporosis, anaemia, diabetes) counts only through a diagnosed event: its onset as a diagnosis, or an event it leads to. "Change in blood pressure" or "proportion reaching the blood pressure goal" is a measurement, so `not_clinical`.

A composite that mixes clinical events with other things is clinical.

### 3. `no_atlas_area` or `other_scope`: does the clinical primary outcome belong to an atlas area?

The areas of this scope (cardiovascular), with what counts for each:

| Area | The primary outcome is |
| --- | --- |
| `CardiovascularDisease` | a composite of cardiovascular events from more than one bed (the usual "major adverse cardiovascular events": cardiovascular death, myocardial infarction, stroke, and the like); cardiovascular death; and any other disease of the heart or blood vessels that no more specific row covers. The atlas defines this area as the whole MeSH tree "Cardiovascular Diseases" minus the cerebrovascular disorders, so it includes atrial fibrillation and other arrhythmias, venous thromboembolism and pulmonary embolism, aortic disease, pulmonary hypertension, valve disease, myocarditis, pre-eclampsia, and cardiovascular events after surgery (for example postoperative atrial fibrillation) |
| `CoronaryHeartDisease` | coronary events as a group (coronary death, myocardial infarction, unstable angina, coronary revascularisation, stent thrombosis, restenosis as a clinical event) |
| `AcuteMyocardialInfarction` | myocardial infarction alone (first or recurrent), or death or clinical events in people being treated for an acute myocardial infarction |
| `Angina` | angina symptoms or attacks |
| `CongestiveHeartFailure` | heart-failure events (admission for or death from heart failure, worsening heart failure), alone or together with cardiovascular death in people who have heart failure; clinical status in heart failure |
| `PeripheralArterialDisease` | limb events (amputation, limb ischaemia, limb revascularisation), claudication symptoms |
| `Stroke` | stroke of either kind, ischaemic or haemorrhagic (first or recurrent; a composite of stroke and transient ischaemic attack counts), or disability, recovery or death after a stroke. Other cerebrovascular disorders without a stroke outcome are no area |
| `Hypertension` | systemic hypertension only: its onset as a diagnosis, or a hypertensive crisis (pulmonary and pregnancy-induced hypertension are `CardiovascularDisease`, ocular and portal hypertension are no area) |
| `Hypercholesterolemia`, `Hyperlipidemia` | only a diagnosed event of the lipid disorder itself (rare) |

Death from any cause takes the area of the disease that defines the trial's population: a heart-failure trial with death as its primary outcome is `CongestiveHeartFailure`; death in people defined by no atlas disease is `no_atlas_area`.

Take the most specific area that covers the whole outcome.

The atlas has other areas, which belong to scopes that have not been drawn. If the clinical primary outcome belongs to one of these and to none of the cardiovascular areas, drop with `other_scope`: diabetes mellitus (onset), diabetic complications (neuropathy, retinopathy, foot ulcer), obesity, chronic kidney disease (kidney failure, dialysis, kidney events), cognitive impairment, Alzheimer's disease, osteoporosis, fractures (hip, spine, wrist, any), falls, chronic lung disease (COPD, emphysema, chronic bronchitis), asthma, pneumonia, arthritis (rheumatoid or osteoarthritis), anaemia, thyroid disease, visual impairment (macular degeneration, glaucoma, macular oedema), chronic liver disease, cancer (prevention or occurrence of cancer, not treatment of an existing cancer).

If the clinical primary outcome belongs to no atlas area at all, drop with `no_atlas_area`. Examples: pain after surgery, infection outside the lungs, response of an existing cancer to chemotherapy, complications of a procedure that are not a disease of the list (contrast nephropathy is a kidney outcome but not chronic kidney disease), bleeding, pregnancy outcomes, psychiatric outcomes, death from any cause in a general or surgical population.

## What you write

One JSON object per line, one line per trial, in the order of the batch, into the answer file you are given:

```
{"nct": "NCT00000000", "decision": "drop", "reason": "not_clinical"}
{"nct": "NCT00000001", "decision": "keep", "compounds": ["Aspirin"], "area": "CardiovascularDisease"}
{"nct": "NCT00000002", "decision": "keep", "compounds": ["Ramipril"], "area": "Stroke", "doubt": "comparator may contain an ACE inhibitor"}
```

- `reason` (drops only): `no_compound_test`, `not_clinical`, `no_atlas_area` or `other_scope`.
- `compounds` (keeps only): the drawn symbols the trial isolates, exactly as written after "drawn for:".
- `area` (keeps only): your best reading of the atlas area of the primary outcome, from the table.
- `doubt` (optional, short): what made you unsure.

Work through the batch in order and append to the answer file every 25 trials or so, so that nothing is lost. Do not skip a trial. When you are done, run the check you are given and fix what it reports until it prints `0 still to answer, 0 problems`.

Do not look anything up, do not open any other file, and do not use what you may remember of a trial's results: results play no part in this pass.
