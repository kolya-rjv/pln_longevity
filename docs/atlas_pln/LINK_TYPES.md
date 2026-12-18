# Link types in the Atlas knowledge base, and what the chainer reasons on

For the PLN team. Written for item G5 of `ACTION_POINTS.md`, after the 18 December 2026 call, where Matthew Ikle asked whether a system should have a small core set of link types or many, and Nil Geisweiller asked to see the actual PLN statements. This page says what we store, what the chainer is given, and what is lost on the way.

Every number on this page is produced by `scripts/atlas/link_types.py`. The counts are read from the knowledge-base files each time the page is built. The chainer's side comes from one recorded run (`link_types_record.json`): a ranking for cardiovascular disease, male, PC group `PC1M`, with the reasoning trace switched on. `python -m scripts.atlas.link_types --check` fails if the page and its inputs disagree. Where a statement could not be checked against the code, section 8 says so.

## 1. The short answer

- **One link type carries a truth value.** It is `(Effect A B sign (stv s c))`. The Atlas files store 1,376 of them, in 7 kinds by what A and B are (a drug and its target, a drug and a disease, a biomarker and a disease, and so on). An eighth kind, a compound's effect on animal lifespan, is not stored: it is built from database rows when a request arrives.
- **The chainer sees none of the kinds.** Each `Effect` is rewritten as one implication between two states: `(Implication (State A) (State B))` for `Pos`, `(Implication (State A) (Not (State B)))` for `Neg`. The chainer is the vendored lib_pln restricted to 3 of its 17 rules: Modus Ponens, Not-elimination and Revision.
- **Everything else is a fact with no truth value.** Which compounds are candidates, which disease is a subtype of which, which biomarker matters for which patient group, which study a link rests on. These facts decide which derived routes are counted and which are treated as independent evidence. No inference rule reads them.
- **What that loses.** A trial outcome, a drug binding its target and a genetic association are the same kind of premise to the rules. Strength and confidence mean different things on each, and the rules multiply them as if they meant the same thing. Section 7 lists the consequences; section 9 asks the question we cannot answer alone.

## 2. Words used on this page

- **Atlas.** The service that ranks interventions for one disease risk of one person. It returns compounds ordered by a score, each with the evidence behind it.
- **Atlas files.** The 7 `.metta` files the ranker was built on: `atlas_linage2_pc.metta`, `atlas_pathways.metta`, `atlas_compounds_cvd.metta`, `atlas_biomarkers_cvd.metta`, `atlas_compounds_risks.metta`, `atlas_layers_risks.metta`, `atlas_ranking.metta`. A request loads the whole application knowledge base (47 files and the chainer library); these are the part the ranking rests on.
- **Candidate, pool.** A candidate is a compound the knowledge base lists for a disease; the pool is all of them.
- **PC group.** A row of a table published with the LinAge2 biological-age clock (Fong et al. 2025): one principal component of the clock's inputs for one sex, such as `PC1M`, with the diseases, ageing mechanisms and causes of death the paper associates with it. A request names the PC groups that contribute most to the person's risk.
- **Tier.** A named level of evidence with one confidence number, from a single table (`kb/rules/epistemic_calibration.metta`): for example `MultipleHumanTrials` 0.85, `SingleHumanTrial` 0.7. The confidence of every `Effect` in the Atlas files is the number of the tier its source note names.
- **Route.** A chain of links from a candidate to the disease. The chainer derives one conclusion per route.
- **Evidence id, stamp.** Each link has an integer id. A conclusion's stamp is the set of ids it was derived from. lib_pln does not combine two premises whose stamps overlap.
- **Leak.** lib_pln's Modus Ponens gives the conclusion the strength 0.02 when the premise has strength 0. We call that constant the leak.

## 3. The one link that carries a truth value

```
(Effect <from> <to> <Pos|Neg> (stv <strength> <confidence>))
```

`Pos` means the first node raises the second, `Neg` means it lowers it. Strength is meant as the size of the effect, whatever its direction; confidence as the weight of the evidence. The link is declared in `kb/rules/pln_deduction.metta` as `(: Effect (-> Atom Atom Atom Atom Atom))`: all four arguments are untyped, so nothing checks what is linked to what. The kinds below are a convention of the builders. This page tells them apart the only way the knowledge base allows: by the prefix of a node's name (`Gene_`, `Pathway_`, `Mech_`, `Biomarker_`), and for diseases and compounds by the facts that list them.

The file that introduced the link gives the reason for having one: deduction matches one shape whatever the source of a fact, and the raw records stay untouched beside it. That reason still holds. Section 7 is about its price.

## 4. The kinds of `Effect`, with counts

**Table 1. The 7 stored kinds.** 1,376 `Effect` atoms in the Atlas files: 1,186 `Neg`, 190 `Pos`. Each atom is followed on the next line of its file by an `EffectSource` fact naming the source; the sixth column counts those by their kind of source.

| Kind (from, to) | Links | `Neg` | `Pos` | Where the sign comes from | Source notes by kind | Files |
|---|---|---|---|---|---|---|
| compound to gene: a drug acts on a protein target | 449 | 356 | 93 | ChEMBL's action type for the drug and target: inhibitor, antagonist, blocker or negative modulator gives `Neg`; agonist, activator, positive modulator or opener gives `Pos`; any other action type gives no link | ChEMBLMechanism 449 | `atlas_compounds_cvd.metta` 75, `atlas_compounds_risks.metta` 374 |
| gene to pathway: a protein drives or restrains a pathway | 10 | 0 | 10 | the gene's role as its UniProt function text states it (the sentence is quoted in the data snapshot); membership of a pathway alone gives a `GeneInPathway` fact and no link | UniProtFunction 10 | `atlas_compounds_cvd.metta` 3, `atlas_layers_risks.metta` 7 |
| pathway to mechanism: more activity of a pathway worsens or protects against an ageing mechanism | 15 | 4 | 11 | a cited review that states the direction; a mixed or context-dependent direction gives no link | ReviewArticle 15 | `atlas_pathways.metta` 15 |
| mechanism to disease: an ageing mechanism raises a disease | 36 | 0 | 36 | a cited human study (a meta-analysis of cohorts, one cohort, one randomized trial) or a review; the LinAge2 table listing the two together is not taken as a sign | MetaAnalysis 24, CohortStudy 9, ReviewArticle 2, RandomizedTrial 1 | `atlas_pathways.metta` 36 |
| compound to disease: a drug lowers or raises a disease outcome in people | 704 | 700 | 4 | an approved indication gives `Neg`; a human study gives `Neg` for a protective result and `Pos` for a harmful one; a study that found no effect gives a `HumanNull` fact and no link | ChEMBLIndication 683, PubMedRandomizedControlledTrial 15, FDALabelIndication 4, PubMedObservationalCohort 2 | `atlas_compounds_cvd.metta` 41, `atlas_compounds_risks.metta` 663 |
| compound to biomarker: a drug lowers or raises a measured quantity | 135 | 124 | 11 | a randomized trial or a meta-analysis of trials stating that the drug lowers (`Neg`) or raises (`Pos`) it | PubMedMetaAnalysis 93, PubMedRandomizedControlledTrial 42 | `atlas_biomarkers_cvd.metta` 27, `atlas_layers_risks.metta` 108 |
| biomarker to disease: a higher level of a measured quantity causes more or less of a disease | 27 | 2 | 25 | human genetic evidence (Mendelian randomization) that a higher level raises (`Pos`) or lowers (`Neg`) the disease; never a pool of drug trials | PubMedMendelianRandomization 27 | `atlas_biomarkers_cvd.metta` 4, `atlas_layers_risks.metta` 23 |

1 of these atoms is the same claim written twice, each time with another citation (`Spermidine` to `CardiovascularDisease`: PMID:27841876 and PMID:36249217). The engine holds the claim once; the ranker gives the second citation a link and an evidence id of its own.

**Table 2. What strength and confidence are on each kind.** The same two numbers, filled by a different rule per kind. The value columns are counted from the files.

| Kind | Strength is | Strength values (links) | Confidence is | Tiers (links) |
|---|---|---|---|---|
| compound to gene | a constant: 0.9 when ChEMBL calls the interaction direct, 0.7 when indirect | 0.9 (449) | the tier of the drug's highest clinical phase in ChEMBL (phase 4: `MultipleHumanTrials`), not of any binding measurement | `MultipleHumanTrials` 0.85 (448), `SingleHumanTrial` 0.7 (1) |
| gene to pathway | a constant, 0.8 | 0.8 (10) | one tier for all, `AnimalStudies_Replicated`, standing for mechanistic consensus | `AnimalStudies_Replicated` 0.65 (10) |
| pathway to mechanism | the floor 0.5: a direction with no size | 0.5 (15) | `MechanisticReview` | `MechanisticReview` 0.55 (15) |
| mechanism to disease | the hazard-ratio rule on a per-unit hazard ratio or relative risk where the source gives one, else the floor 0.5 | 0.5 (29), 0.6 (7) | by the kind of source: cohorts `Epidemiological`, one trial `SingleHumanTrial`, a review `MechanisticReview` | `Epidemiological` 0.6 (33), `MechanisticReview` 0.55 (2), `SingleHumanTrial` 0.7 (1) |
| compound to disease | s = x / (x + k), where x is the absolute value of the logarithm of the trial's primary-endpoint hazard ratio or relative risk and k is the median x of the approved cardiovascular drugs; the floor 0.5 when no usable ratio exists | 0.5 (597), 0.390972 (9), 0.621811 (9), and 34 other values between 0.23365 and 0.877962 | `MultipleHumanTrials` for an approved indication whatever the grading trial's design; a study of an unapproved use takes its design's tier | `MultipleHumanTrials` 0.85 (687), `SingleHumanTrial` 0.7 (15), `Epidemiological` 0.6 (2) |
| compound to biomarker | the floor 0.5: the size of the change is kept in the source note, not in the truth value | 0.5 (135) | by design: one trial `SingleHumanTrial`, a meta-analysis or two trials `MultipleHumanTrials` | `MultipleHumanTrials` 0.85 (95), `SingleHumanTrial` 0.7 (40) |
| biomarker to disease | the floor 0.5: direction only; the per-unit estimate is kept in the source note | 0.5 (27) | one tier for all, `MendelianRandomization` | `MendelianRandomization` 0.75 (27) |

803 of the 1,376 links (58%) carry the strength 0.5, the builders' floor for "a direction is established, no size is". On those links the strength says nothing about the size of the effect.

### Links built when a request arrives

- **Compound to animal lifespan** (the eighth kind). The rows of the DrugAge database (`UsesIntervention`, `AvgLifespanChangePercent`, `UsesSpecies` and others; 3,423 rows in this build) carry no truth value. A rule (`drugage-effect` in `kb/rules/drugage_calibration.metta`) turns one row into `(Effect <compound> Lifespan <sign> (stv s c))`: the sign is the sign of the reported change in lifespan, the strength is |change| / (|change| + a constant), the confidence is a tier by the animal's clade, lowered when the result was not significant (rows of the Interventions Testing Program have a tier of their own). Python then pools a compound's rows by paper, with a port of lib_pln's revision formula, into at most one lifespan-raising and one lifespan-lowering link per compound. In the recorded run the chainer was given 1,270 such links for 1,035 compounds (864 `Pos`, 406 `Neg`); 74 of them, for 56 compounds, start at a compound that is a candidate of some Atlas pool.
- **Animal lifespan to human lifespan.** One link per candidate of the request with animal evidence (37 in the recorded run), `Pos`, strength 1.0. Its confidence is the tier `AnimalStudies_Replicated` (0.65) when any of the compound's rows is in a vertebrate, else `AnimalStudies_Single` (0.5) (`atlas-translation` in `atlas_ranking.metta`). It stands for the step from animals to people. The ranker renames the end of the DrugAge link to `AnimalLifespan` and puts this link between it and `Lifespan`.
- **Lifespan to mortality.** One stored link outside the Atlas files, `(Effect Lifespan Mortality Neg (stv 1.0 1.0))` in `kb/rules/drugage_calibration.metta`. It turns "raises lifespan" into "lowers mortality" so that one sign convention (`Neg` is good) holds everywhere.

### Other links in the loaded knowledge base

A request loads the whole application knowledge base, so the chainer's reader also finds the 25 `Effect` atoms stored outside the Atlas files (in `drugage_calibration.metta`, `lifestyle_evidence.metta`, `linage2_core.metta`, `mechanistic_bridges.metta`, `supplement_evidence.metta`) and lifts 5 hazard-ratio records (`HasPredictor`, `HasOutcome`, `EffectValue`) into links. Apart from the lifespan-to-mortality link these belong to other parts of the application (the GrimAge, hallmark, LinAge2 and supplement layers). 24 of the 25 write the truth value over several lines or with a call to the tier table, which the runtime evaluates at load. A record link can end a chain and never continue one, and the Atlas read-out does not count a route that ends on one. None of these links is on a counted disease route of the recorded run; the lifespan-to-mortality link is the last link of every animal lifespan route.

In total the ranker reports 2,713 links in the recorded run: 1,401 from the stored `Effect` atoms (1,376 in the Atlas files and 25 outside), 1,270 pooled DrugAge links, 5 records and 37 animal-to-human links. None was skipped.

## 5. From `Effect` to the statement the chainer reasons on

The mapping is in `pln_chat/core/pln_chainer.py` (class `_Encoding`, function `_run`). It was checked for this page against the code, against the sentences that class produced in the recorded run, and against the rule applications in the trace.

1. A node X becomes the term `(State X)`. There is no sentence about a node on its own and no base rate.
2. A link `(Effect A B Pos (stv s c))` with evidence id k becomes the sentence `((Implication (State A) (State B)) (stv q c))` with stamp `(k)`.
3. A link with sign `Neg` becomes `((Implication (State A) (Not (State B))) (stv q c))`.
4. The strength of the sentence is not s but q = e + (1 - e) s, where e = 0.02 is the leak, read from the library when it loads. Step 6 says why.
5. The candidate A is asserted as the one premise `((State A) (stv 1.0 1.0))` with stamp `(0)`, and the derivation is run. Then it is run again with `((State A) (stv 0.0 1.0))`.
6. A route's reported strength is the difference between the two runs, divided by (1 - e) once per link. Modus Ponens and Not-elimination are linear in the premise's strength, so that difference is exactly the product of the link strengths s. The sign is `Neg` when the route has an odd number of `Neg` links.

The names sent to the engine are opaque (`n0`, `n1`, ...), so that no compound name can collide with a form the engine's sandbox refuses. For the first example of Table 3 the sentence as sent in the recorded run was:

```
(Sentence ((Implication (State n1377) (Not (State n234))) (stv 0.73317442 0.85)) (2220))
```

with `n1377` standing for `Rosuvastatin` and `n234` for `CardiovascularDisease`.

### The rules

The chainer is patham9's PLN as ported to PeTTa (`vendor/pln_fork/`, provenance in `PROVENANCE.md`), cut down by a script to 3 of its 17 inference rules. The three kept rules and their formulas, as the file has them:

```
(= (Truth_ModusPonens (stv $f1 $c1) (stv $f2 $c2)) 
   (stv (+ (* $f1 $f2) (* 0.02 (- 1 $f1)))
        (* $c1 $c2)))
(= (Truth_Negation (stv $s $c))
   (stv (- 1.0 $s) $c))
(= (Truth_Revision (stv $f1 $c1) (stv $f2 $c2))
   (let* (($w1 (Truth_c2w $c1))
          ($w2 (Truth_c2w $c2))
          ($w (+ $w1 $w2))
          ($f (/safe (+ (* $w1 $f1) (* $w2 $f2)) $w))
          ($c (Truth_w2c $w)))
         (stv (min 1.0 $f)
              (min 1.0 (max (max $c $c1) $c2)))))

(= (|- ($A $T1) 
       ((Implication $A $B) $T2))
   ($B (Truth_ModusPonens $T1 $T2)))
(= (|- ((Not $A) $T)) ($A (Truth_Negation $T)))
(= (|- ($T $T1) 
       ($T $T2))
   ($T (Truth_Revision $T1 $T2)))
```

Left out: Deduction, Induction, Abduction, both Inversions, Equivalence, Transitive Similarity, Evaluation-Implication, Member-Deduction, Symmetric Modus Ponens and the three Evaluation-with-Inheritance rules, together with the consistency checks on node probabilities. Nothing that is kept needs a base rate.

Inside a derivation only Modus Ponens and Not-elimination fire. The derivation starts with one task, the premise about the candidate, so every task carries the id 0 in its stamp. A two-premise rule pairs a task with a belief whose stamp is disjoint from the task's, which leaves only the link sentences; and Revision needs both premises to be about the same term, which a state and an implication never are. This is an argument from the library's `PLN.Derive` and our `_run`; the recorded run is consistent with it: 581 applications of Modus Ponens and 370 of Not-elimination are in the trace, and for 45 of the 108 ranked compounds two routes end on the same node and stay two conclusions. Revision is applied later, by the read-out ("After the chainer" below).

### One real link of each kind

**Table 3.** The stored atom, where it is stored, and the statement the chainer is given for it, with the strength q of step 4.

| Kind | Stored atom | File | Statement given to the chainer (strength, confidence) |
|---|---|---|---|
| compound to disease | `(Effect Rosuvastatin CardiovascularDisease Neg (stv 0.727729 0.85))` | `atlas_compounds_cvd.metta:605` | `(Implication (State Rosuvastatin) (Not (State CardiovascularDisease)))` (0.733174, 0.85) |
| compound to biomarker | `(Effect Rosuvastatin Biomarker_LDLCholesterol Neg (stv 0.5 0.7))` | `atlas_biomarkers_cvd.metta:130` | `(Implication (State Rosuvastatin) (Not (State Biomarker_LDLCholesterol)))` (0.51, 0.7) |
| biomarker to disease | `(Effect Biomarker_LDLCholesterol AcuteMyocardialInfarction Pos (stv 0.5 0.75))` | `atlas_layers_risks.metta:313` | `(Implication (State Biomarker_LDLCholesterol) (State AcuteMyocardialInfarction))` (0.51, 0.75) |
| compound to gene | `(Effect Adalimumab Gene_TNF Neg (stv 0.9 0.85))` | `atlas_compounds_risks.metta:4040` | `(Implication (State Adalimumab) (Not (State Gene_TNF)))` (0.902, 0.85) |
| gene to pathway | `(Effect Gene_TNF Pathway_NFKBSignaling Pos (stv 0.8 0.65))` | `atlas_layers_risks.metta:252` | `(Implication (State Gene_TNF) (State Pathway_NFKBSignaling))` (0.804, 0.65) |
| pathway to mechanism | `(Effect Pathway_NFKBSignaling Mech_Inflammation Pos (stv 0.50 0.55))` | `atlas_pathways.metta:182` | `(Implication (State Pathway_NFKBSignaling) (State Mech_Inflammation))` (0.51, 0.55) |
| mechanism to disease | `(Effect Mech_Inflammation CardiovascularDisease Pos (stv 0.50 0.70))` | `atlas_pathways.metta:215` | `(Implication (State Mech_Inflammation) (State CardiovascularDisease))` (0.51, 0.7) |

What each of these links rests on, as its `EffectSource` fact records it:

- `Rosuvastatin` to `CardiovascularDisease`: ChEMBLIndication, tier `MultipleHumanTrials`, reference "CHEMBL1496:phase4:D002318,D003324,D050197; PMID:18997196; JUPITER; RCT; hazard ratio 0.56 (0.46-0.69) vs placebo; endpoint: MI, stroke, arterial ..."; study ids PMID:18997196, CHEMBL1496:phase4.
- `Rosuvastatin` to `Biomarker_LDLCholesterol`: PubMedRandomizedControlledTrial, tier `SingleHumanTrial`, reference "PMID:18997196; JUPITER; RandomizedControlledTrial; 50% lower LDL cholesterol vs placebo"; study ids PMID:18997196.
- `Biomarker_LDLCholesterol` to `AcuteMyocardialInfarction`: PubMedMendelianRandomization, tier `MendelianRandomization`, reference "PMID:22607825; MendelianRandomization; odds ratio 2.13 (1.69-2.69) per 1 SD increase in LDL cholesterol; myocardial infarction"; study ids PMID:22607825.
- `Adalimumab` to `Gene_TNF`: ChEMBLMechanism, tier `MultipleHumanTrials`, reference "CHEMBL1201580:INHIBITOR:CHEMBL1825:TNF".
- `Gene_TNF` to `Pathway_NFKBSignaling`: UniProtFunction, tier `AnimalStudies_Replicated`, reference "UniProt:P01375".
- `Pathway_NFKBSignaling` to `Mech_Inflammation`: ReviewArticle, tier `MechanisticReview`, reference "PMID:17964225".
- `Mech_Inflammation` to `CardiovascularDisease`: RandomizedTrial, tier `SingleHumanTrial`, reference "PMID:28845751".

### One route, rule by rule

From the recorded run: `Rosuvastatin` to `Biomarker_LDLCholesterol` to `AcuteMyocardialInfarction`, one of the routes of Rosuvastatin. The link strengths are 0.5 and 0.5, the confidences 0.7 and 0.75. Each truth value is given twice: with the compound asserted, and without. These are the values `PLN.Derive` left in its belief list, read back, not recomputed.

| Link | Rule | Premises: term, truth value with the compound / without | Conclusion | Stamp |
|---|---|---|---|---|
| 1 | ModusPonens | `(State Rosuvastatin)` (1, 1) / (0, 1)<br>`(Implication (State Rosuvastatin) (Not (State Biomarker_LDLCholesterol)))` (0.51, 0.7) / (0.51, 0.7) | `(Not (State Biomarker_LDLCholesterol))` (0.51, 0.7) / (0.02, 0.7) | (0 2219) |
| 1 | NegationElimination | `(Not (State Biomarker_LDLCholesterol))` (0.51, 0.7) / (0.02, 0.7) | `(State Biomarker_LDLCholesterol)` (0.49, 0.7) / (0.98, 0.7) | (0 2219) |
| 2 | ModusPonens | `(State Biomarker_LDLCholesterol)` (0.49, 0.7) / (0.98, 0.7)<br>`(Implication (State Biomarker_LDLCholesterol) (State AcuteMyocardialInfarction))` (0.51, 0.75) / (0.51, 0.75) | `(State AcuteMyocardialInfarction)` (0.2601, 0.525) / (0.5002, 0.525) | (0 345 2219) |

The read-out, which is ours and not a PLN rule: strength = |0.2601 - 0.5002| / 0.9604 = 0.25, the product of the two link strengths; sign `Neg`; confidence = the library's 0.525 (the product of the two confidences) times 0.9 = 0.4725. The factor is 0.9 per link after the first, a discount the application had before lib_pln was adopted and has kept (`chain_confidence: legacy`).

Over the whole recorded run the trace holds 353 conclusions. For 353 of them the reported strength equals the product of the link strengths. 951 rule applications were recomputed with the library's own `Truth_` functions; 951 matched and 0 did not.

That is the honest summary of the mapping: **the numbers the chainer returns are the numbers a plain product of strengths and confidences gives.** The encoding was built to make it so. What lib_pln contributes is the enumeration of routes, the stamp rule (a link is used once on a route, so a cycle ends), and the bounded queues with a test of completeness (queue size 256 in this run, every derivation complete).

### A chain through a mechanism

The four mechanism-side kinds of Table 3 form one chain: `Adalimumab` to `Gene_TNF` to `Pathway_NFKBSignaling` to `Mech_Inflammation` to `CardiovascularDisease`. For this page the chainer was asked to derive it, in a second load of the same knowledge base and with the functions the ranker uses (5 rule applications, 5 reproduced):

| Link | Rule | Premises: term, truth value with the compound / without | Conclusion | Stamp |
|---|---|---|---|---|
| 1 | ModusPonens | `(State Adalimumab)` (1, 1) / (0, 1)<br>`(Implication (State Adalimumab) (Not (State Gene_TNF)))` (0.902, 0.85) / (0.902, 0.85) | `(Not (State Gene_TNF))` (0.902, 0.85) / (0.02, 0.85) | (0 79) |
| 1 | NegationElimination | `(Not (State Gene_TNF))` (0.902, 0.85) / (0.02, 0.85) | `(State Gene_TNF)` (0.098, 0.85) / (0.98, 0.85) | (0 79) |
| 2 | ModusPonens | `(State Gene_TNF)` (0.098, 0.85) / (0.98, 0.85)<br>`(Implication (State Gene_TNF) (State Pathway_NFKBSignaling))` (0.804, 0.65) / (0.804, 0.65) | `(State Pathway_NFKBSignaling)` (0.0968, 0.5525) / (0.7883, 0.5525) | (0 79 1144) |
| 3 | ModusPonens | `(State Pathway_NFKBSignaling)` (0.0968, 0.5525) / (0.7883, 0.5525)<br>`(Implication (State Pathway_NFKBSignaling) (State Mech_Inflammation))` (0.51, 0.55) / (0.51, 0.55) | `(State Mech_Inflammation)` (0.0674, 0.3039) / (0.4063, 0.3039) | (0 79 1144 1960) |
| 4 | ModusPonens | `(State Mech_Inflammation)` (0.0674, 0.3039) / (0.4063, 0.3039)<br>`(Implication (State Mech_Inflammation) (State CardiovascularDisease))` (0.51, 0.7) / (0.51, 0.7) | `(State CardiovascularDisease)` (0.053, 0.2127) / (0.2191, 0.2127) | (0 79 1144 1538 1960) |

Read-out: strength 0.18 = 0.9 x 0.8 x 0.5 x 0.5, sign `Neg`, confidence 0.2127 x 0.729 = 0.1551. In words: a database entry that a drug inhibits a protein, a sentence about the protein's function, a review's statement about a pathway and one randomized trial are multiplied into "adalimumab lowers cardiovascular disease, strength 0.18".

No request counts this chain: Adalimumab is not in the candidate pool of cardiovascular disease. That is the general state of the mechanism side, for two reasons. First, few chains are complete: with 10 gene-to-pathway links, 11 compounds have a signed chain of the four kinds to some disease (59 pairs of a compound and a disease), and for 4 of them the chain ends at a disease whose pool holds the compound. A request counts such a chain only when its PC groups list the mechanism. Second, a complete chain multiplies down: this one is worth strength x confidence = 0.0279, against 0.425 for an approved drug's link at the floor strength. In the recorded run the counted routes are 175 of one link (compound to disease), 128 of two links through a biomarker, 0 through a mechanism, and 50 through animal lifespan.

**Table 4. Stored links against links on a counted disease route, in the recorded run.**

| Kind | Stored | On a counted route of this request |
|---|---|---|
| compound to gene | 449 | 0 |
| gene to pathway | 10 | 0 |
| pathway to mechanism | 15 | 0 |
| mechanism to disease | 36 | 0 |
| compound to disease | 704 | 175 |
| compound to biomarker | 135 | 61 |
| biomarker to disease | 27 | 9 |

A request for another disease or PC group counts other links, so the last column is this request's, not the knowledge base's.

### The request-time links on a route

`Rapamycin` to `AnimalLifespan` to `Lifespan` to `Mortality` for Rapamycin, from the same recorded run (the first link pools 18 papers; translation tier `AnimalStudies_Replicated`):

| Link | Rule | Premises: term, truth value with the compound / without | Conclusion | Stamp |
|---|---|---|---|---|
| 1 | ModusPonens | `(State Rapamycin)` (1, 1) / (0, 1)<br>`(Implication (State Rapamycin) (State AnimalLifespan))` (0.395, 0.9779) / (0.395, 0.9779) | `(State AnimalLifespan)` (0.395, 0.9779) / (0.02, 0.9779) | (0 2152) |
| 2 | ModusPonens | `(State AnimalLifespan)` (0.395, 0.9779) / (0.02, 0.9779)<br>`(Implication (State AnimalLifespan) (State Lifespan))` (1, 0.65) / (1, 0.65) | `(State Lifespan)` (0.4071, 0.6356) / (0.0396, 0.6356) | (0 2152 2708) |
| 3 | ModusPonens | `(State Lifespan)` (0.4071, 0.6356) / (0.0396, 0.6356)<br>`(Implication (State Lifespan) (Not (State Mortality)))` (1, 1) / (1, 1) | `(Not (State Mortality))` (0.419, 0.6356) / (0.0588, 0.6356) | (0 1455 2152 2708) |
| 3 | NegationElimination | `(Not (State Mortality))` (0.419, 0.6356) / (0.0588, 0.6356) | `(State Mortality)` (0.581, 0.6356) / (0.9412, 0.6356) | (0 1455 2152 2708) |

Read-out: strength 0.3827, sign `Neg`, confidence 0.5149. Rapamycin has no counted disease route in this request, so this is all of its score; it is ranked 88 of 108.

### After the chainer

The chainer's conclusions are routes. What turns routes into a ranking is in `atlas_ranking.metta` and `pln_chat/core/atlas_ranker.py`, and is not chaining:

- A route counts when it ends at the disease or a subtype, and either is a single compound-to-disease link or passes through a mechanism or biomarker that the request's PC groups make relevant. A route to mortality through animal lifespan counts when a requested PC group lists the disease as a cause of death.
- Counted routes of one sign are combined with the library's `Truth_Revision`, best first, each route joined only if it shares no evidence unit with those already taken. An evidence unit is a link's id, or a study id when an `EvidenceId` fact says two links rest on one study.
- The value of a side (protective or harmful) is the larger strength times confidence of its best route and of the revised conclusion. The score is the protective value minus the harmful value.

For Rosuvastatin in the recorded run: 4 counted routes, of which 1 entered the revision, because the others share an evidence unit with it (the same trial or the same approval); protective value 0.6186 = 0.727729 x 0.85, read from the best route; rank 1.

## 6. Facts that carry no truth value

The Atlas files hold 6,678 facts of 39 kinds beside the 1,376 `Effect` atoms (type declarations and rule definitions not counted). None has a truth value. They are grouped below by who reads them during a request. The last column says whether the fact is in the text the engine loads; the ranker leaves the provenance lines out to save memory.

**Matched by a query of the ranker in the loaded knowledge base.**

| Fact | Atoms | Used for | Loaded |
|---|---|---|---|
| `CandidateFor` | 1,459 | the candidate pool of a disease: the compounds a request for it ranks | yes |
| `Approved` | 687 | the compound has a labelled indication for the disease; puts the item in the "treatment" section; the score does not read it | yes |
| `HumanNull` | 15 | a human outcome study that found no effect; becomes a truth value at request time (see below) | yes |
| `EvidenceId` | 968 | the study a link rests on; two links with the same id count as one piece of evidence when routes are revised | yes |
| `DiseaseLabel` | 41 | the name the calling service sends for a disease, mapped to the symbol | yes |
| `DiseaseText` | 36 | the LinAge2 table's own wording for a disease; a second way to resolve a name | yes |
| `DisplayName` | 80 | the human name of a compound whose symbol is not its name | yes |
| `Inheritance` | 15 | disease subtype: a route that ends at a subtype counts for the parent (see below) | yes |
| `PCGroupWindow` | 56 | a row of the LinAge2 table exists: a PC group in a risk window | yes |
| `PCAssociatedDisease` | 313 | the row lists the disease; makes a biomarker relevant when the disease is the condition the biomarker defines | yes |
| `PCMechanism` | 78 | the row lists the ageing mechanism; a route through that mechanism then counts | yes |
| `PCCauseOfDeath` | 128 | the row lists the disease as a cause of death; lets animal lifespan evidence into the score | yes |
| `PCRecommends` | 96 | the row's lifestyle advice; returned with the answer, not scored | yes |
| `PCScreening` | 76 | the row's screening advice; returned, not scored | yes |
| `PCPreventiveCare` | 26 | the row's preventive-care advice; returned, not scored | yes |
| `BiomarkerRelevance` | 6 | the condition a biomarker defines (LDL cholesterol: hypercholesterolaemia); decides whether a route through the biomarker counts for a request | yes |

**Read by Python from the file text during a request.**

| Fact | Atoms | Used for | Loaded |
|---|---|---|---|
| `EffectSource` | 1,376 | the provenance of one `Effect`: kind of source, reference, evidence tier; shown with each route, and compared with the link's confidence | no |
| `CandidateExcluded` | 319 | a compound a source lists for the disease and the approval rule refused, with the reason; read when a caller asks about a compound by name | no |
| `OutcomeRatioHalfSaturation` | 1 | the constant k of the compound-to-disease strength rule; read when evidence for a compound the files do not hold is built during a request | yes |

**Read by no request (kept for the builders, the evaluation scripts and people).**

| Fact | Atoms | Used for | Loaded |
|---|---|---|---|
| `ApprovedSource` | 39 | where a curated approval was read (a drug label) | no |
| `CandidateReason` | 79 | why a compound is in a pool | no |
| `CandidateUnlinked` | 9 | a candidate for which no link could be built | no |
| `MechanismNotLinked` | 122 | a drug-target action that gave no link (an action type with no direction) | no |
| `GeneInPathway` | 151 | a gene is a member of a pathway, with no direction; no link and no route | yes |
| `GeneInPathwaySource` | 151 | where a pathway membership was read | no |
| `MechanismPathway` | 30 | the calling service's table of mechanisms and pathways, with its rating; the evaluation baseline reads it | yes |
| `BiomarkerName` | 5 | a biomarker's human name | yes |
| `BiomarkerRelevanceSource` | 6 | the definition a `BiomarkerRelevance` rests on | yes |
| `PCGroupSex` | 34 | the sex of a PC group | yes |
| `PCAssociatedFactor` | 142 | a risk factor the row lists | yes |
| `ComplicationOf` | 1 | one disease is a complication of another | yes |
| `PathwayGO` | 25 | a pathway's Gene Ontology id | yes |
| `PathwayReactome` | 19 | a pathway's Reactome id | yes |
| `PathwayText` | 23 | the source wording of a pathway | yes |
| `MechanismText` | 9 | the source wording of a mechanism | yes |
| `FactorText` | 19 | the source wording of a risk factor | yes |
| `LifestyleText` | 4 | the source wording of a lifestyle item | yes |
| `ScreeningText` | 33 | the source wording of a screening item | yes |
| `PreventiveText` | 1 | the source wording of a preventive-care item | yes |

Three of these deserve a sentence each, because they do work a PLN rule might be expected to do:

- **`Inheritance`** is not used by any inference rule. `atlas-disease-target` collects a disease and its subtypes, four levels down, and a route that ends at any of them counts for the disease with its truth value unchanged. In the recorded request `CardiovascularDisease` stands for 6 nodes (`CardiovascularDisease`, `CoronaryHeartDisease`, `AcuteMyocardialInfarction`, `Angina`, `CongestiveHeartFailure`, `PeripheralArterialDisease`). Evidence about heart attack is evidence about cardiovascular disease at full strength. The same predicate also files species under `Vertebrate`, which picks the tier of the animal-to-human link.
- **`EvidenceId`** is our independence judgement. It is what stops one trial, restated as a drug-to-disease link and a drug-to-biomarker link, from being revised with itself.
- **`HumanNull`** has no truth value in the file and gets one at request time: strength 0.0 at its tier's confidence, revised into the protective side, so that a trial that found nothing lowers the score.

The same load also holds the patient-safety facts (2,951 atoms: `SafetyAge`, `SafetyCondition`, `SafetyDrug`, `SafetyLab`, `SafetyMember`), which are queried only when a request describes a patient, the DrugAge rows, and the facts of the rest of the application. None of those is an `Effect`.

## 7. What a single predicate loses

Stated plainly: **the rules do not tell a trial outcome, a binding fact and a genetic association apart.** All three reach the chainer as `(Implication (State A) (State B))` or its negated form, and the same Modus Ponens formula is applied to each. Three links from Table 3, side by side:

| Link | What the source is | Sign | Strength | Confidence |
|---|---|---|---|---|
| `Rosuvastatin` to `CardiovascularDisease` | an approved drug's link, graded by a randomized trial's hazard ratio for a disease outcome | Neg | 0.727729 | 0.85 |
| `Adalimumab` to `Gene_TNF` | a database entry that the drug inhibits the protein | Neg | 0.9 | 0.85 |
| `Biomarker_LDLCholesterol` to `AcuteMyocardialInfarction` | a genetic (Mendelian randomization) estimate that the biomarker causes the disease | Pos | 0.5 | 0.75 |

The binding fact has the highest strength of the three and the same confidence as the outcome trial. Nothing in the rules knows that 0.9 is a constant chosen for "direct interaction" and that 0.727729 was computed from a hazard ratio.

What follows from it, each point checked against the code or the files:

1. **Strength is not one quantity.** By kind it is a function of a hazard ratio, a constant for a kind of interaction, a constant for a kind of statement, a function of a percent change in animal lifespan, or a placeholder (58% of stored links carry the floor 0.5). Modus Ponens uses each as the probability of the consequent given the antecedent, and a route's strength is their product.
2. **Confidence is not one quantity either.** On a stored link it is always a tier's number, but the tier describes different things: the design of the study behind the link, or (compound to gene) how far the drug got in clinical development, or (gene to pathway) a fixed stand-in for textbook knowledge. Revision turns each into a weight, w = c / (1 - c), and adds the weights. Pooled the same way, the 18 animal papers behind Rapamycin's lifespan link give it a confidence of 0.9779, above the highest tier of any stored human link (0.85).
3. **Association and causation look the same.** A cohort's association, a randomized trial and a Mendelian randomization estimate differ in the tier, which lowers or raises the confidence. Nothing marks a link as causal or not, and no rule treats a chain of two associations differently from a chain of two causal links.
4. **A surrogate is not marked as one.** That a route goes through a biomarker is known only from the `Biomarker_` prefix of a node name. One rule uses it, in Python: a protective route through a biomarker is dropped when it rests on a study that measured the outcome itself and found nothing.
5. **Transfer between populations is one hand-made link.** Animal to human is the `AnimalLifespan` to `Lifespan` link with a confidence of 0.65 or 0.5. Subtype to parent disease is no link at all (section 6). Trial population to the person asked about is not represented.
6. **There is no deduction with base rates.** With no node probabilities, strengths simply multiply, so a long chain's strength falls toward zero whatever its links mean (the mechanism chain of section 5). Today's answers come from routes of one and two links (Table 4), which is why the difference between kinds has not yet shown up as a wrong ranking. It will as soon as longer routes count.
7. **Relevance to the person is outside the logic.** Which mechanisms and biomarkers matter for a PC group is decided by matching facts, and a route is either counted in full or not at all.

Where the kind of a link does enter, all of it outside the inference rules: the builders choose the strength rule and the tier by kind (Table 2); the read-out reads node names to decide relevance and to recognise a surrogate; and each item reports, for the reader only, which kinds of evidence it has.

## 8. What this page could not verify

- **That the vendored rules are the rules the PLN team would recognise.** We checked our use of the library against the library file. We did not check the library's formulas against the PLN book or against current PLN; the comments in the file cite the book's sections 5.7.1 and 5.10.2, and we take that on trust.
- **That Revision never fires inside a derivation** is an argument from reading the code, supported by the recorded run. The trace is built along routes, so it would not show a revision if one happened, and no test exercises the claim directly.
- **The last sentence of point 6 in section 7** is a prediction, not a finding.
- **The medical content of the links.** The source of every sign is recorded in the data snapshots under `data/atlas/`, and for a link with a PubMed source the builders check a quoted sentence against the PubMed record. This page re-checked none of that and makes no claim that the links are medically right.
- **The numbers of one request.** Tables 1 and 2 and section 6 describe the stored knowledge base and hold for every request. The route counts, Table 4 and the worked routes are those of one request (cardiovascular disease, male, `PC1M`, all risk windows) on knowledge base version `879b24a4c5e7`. No other request was recorded for this page.
- **Other chainers.** PeTTaChainer and the current `trueagi-io/PLN` are other chainers with their own truth-value rules. Nothing on this page was run on them; `docs/pettachainer_spike/RESULTS.md` reports four small cases run on PeTTaChainer.

## 9. The open question

This is decision 4 of `ACTION_POINTS.md` ("How do strength and transfer work?"). The decision is ours to take, and we do not want to take it without the PLN team: **how should strength and transfer work across links this different?**

Concretely, with the kinds of Table 1 in front of you:

- **One predicate or several?** We could keep `Effect` and attach the kind as a fact, or store a trial outcome, a binding fact and a genetic association as different link types (or as `Evaluation` links over different predicates) with a rule for each. Which does PLN want, and what should a rule that crosses kinds look like?
- **What should strength be on each kind?** For a trial that reports both arms' counts we can now write a conditional probability and its complement (`TWO_SIDED_RULES.md`). For a hazard ratio, a change in a continuous biomarker, a per-unit genetic estimate and a binding fact we have no agreed mapping to a probability; today the first uses a saturating function and the others a constant.
- **How should an association be carried as against a causal estimate?** A lower confidence is all we have. Is there a PLN form for "A predicts B" that does not license "intervening on A changes B"?
- **How should evidence transfer?** From animals to people, from a subtype to its parent disease, from a trial's population to one person, and from a biomarker to the outcome it stands for. Each is now either a constant link or no step at all. Should each be an explicit rule with its own truth value, and is `Inheritance` the right link for it?
- **Does deduction need base rates here?** Without node probabilities we cannot use the deduction formula, and chains multiply. Is there a sensible prior for "this disease state" or "this pathway is active", or is Modus Ponens on implications the right tool and the chains should simply stay short?

We would rather change the representation once, on your advice, than tune numbers on a form that cannot express the difference between these links.
