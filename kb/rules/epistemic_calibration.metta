;; ==========================================
;; EPISTEMIC CALIBRATION: Confidence Mapping
;; ==========================================
;; Maps raw evidence types to their fixed confidence (c) values in PLN.
;; EvidenceCategory instances are declared here as the single authority.

;; ------------------------------------------
;; EvidenceCategory enumeration
;; ------------------------------------------
(: RCT_Human EvidenceCategory)
(: ITP_Positive EvidenceCategory)
(: ITP_Negative EvidenceCategory)
(: MultipleHumanTrials EvidenceCategory)
(: MendelianRandomization EvidenceCategory)
(: SingleHumanTrial EvidenceCategory)
(: AnimalStudies_Replicated EvidenceCategory)
(: Epidemiological EvidenceCategory)
(: MechanisticReview EvidenceCategory)
(: AnimalStudies_Single EvidenceCategory)
(: Preprint EvidenceCategory)
(: InVitro EvidenceCategory)
(: TraditionalUse EvidenceCategory)

;; ------------------------------------------
;; Confidence mapping function
;; ------------------------------------------
(: evidence-confidence (-> EvidenceCategory Number))

;; High Confidence (Clinical / Standardized)
;; RCT_Human remains a legacy category. Use SingleHumanTrial for an individual trial.
(= (evidence-confidence ITP_Positive) 0.90)
(= (evidence-confidence ITP_Negative) 0.90)        ; High confidence in negative results too
(= (evidence-confidence MultipleHumanTrials) 0.85)
;; MendelianRandomization: a human genetic causal estimate (variants that shift a biomarker from conception, so
;; allocation is random with respect to confounders, as in a trial), used ONLY for the DIRECTION of a biomarker's effect
;; on an outcome (atlas_biomarkers_cvd.metta, data/atlas/biomarkers_cvd.json; the links carry the strength floor, since a
;; lifelong genetic exposure per each source's own unit says nothing about the size of a drug's effect). Replication is
;; uneven across the layer's sources: LDL (Ference 2012) pools 9 variants in 6 genes over non-overlapping cohorts and BMI
;; (Dale 2017) 14 prospective studies plus a consortium, but systolic blood pressure (Ference 2019) is one UK Biobank
;; median split, and HbA1c (Au Yeung 2018) is UK Biobank with one external replication. 0.75 sits between
;; SingleHumanTrial (0.70) and MultipleHumanTrials (0.85) for the direction claim only: randomised and human like a trial,
;; and the same direction is corroborated for LDL, systolic blood pressure and HbA1c by RCT meta-analyses of lowering
;; them (CTT 2010, Ettehad 2016, Ray 2009) and for BMI by a meta-analysis of five MR studies (Riaz 2018), all recorded as
;; `supporting` in the snapshot, so a direction is less likely to be wrong than one trial's result; below replicated
;; trials because it rests on untestable instrument assumptions (no horizontal pleiotropy, no canalisation) and, for two
;; of the four sources, on essentially one cohort. A single-cohort, uncorroborated MR would not justify more than 0.70.
;; ONLY for an MR estimate of a biomarker's effect on an outcome; never for a compound, and never for an observational
;; association.
(= (evidence-confidence MendelianRandomization) 0.75)

;; Moderate Confidence
(= (evidence-confidence SingleHumanTrial) 0.70)
(= (evidence-confidence AnimalStudies_Replicated) 0.65)
(= (evidence-confidence Epidemiological) 0.60)

;; Low / Preliminary Confidence
;; MechanisticReview: a peer-reviewed review that STATES a direction (more X worsens / protects
;; against Y) between two mechanism-level categories, with no effect size: a pathway and an ageing
;; mechanism, or an ageing mechanism and a disease (atlas_pathways.metta, data/atlas/pathways.json).
;; 0.55 sits between AnimalStudies_Single (0.50) and Epidemiological (0.60): a review summarises many
;; studies, so it is stronger than one animal study, but its directional claim rests mostly on animal
;; and cell work and links two abstract categories, one step more removed than a replicated animal
;; result for one intervention (AnimalStudies_Replicated, 0.65, the stand-in mechanistic_bridges.metta
;; uses for mechanistic consensus and leaves to a dedicated tier) or a human cohort (Epidemiological).
(= (evidence-confidence MechanisticReview) 0.55)
(= (evidence-confidence AnimalStudies_Single) 0.50)
(= (evidence-confidence Preprint) 0.40)
(= (evidence-confidence InVitro) 0.35)
(= (evidence-confidence TraditionalUse) 0.20)

;; ------------------------------------------
;; Helper: build an STV from strength + evidence type
;; ------------------------------------------
;; Usage: (apply-tv 0.85 AnimalStudies_Replicated) -> (stv 0.85 0.65)
(= (apply-tv $strength $evidence-type)
   (stv $strength (evidence-confidence $evidence-type)))

;; ------------------------------------------
;; SelectionBasis confidence mapping (GenAge)
;; When a gene has multiple selection bases,
;; PLN should use the maximum, not average.
;; ------------------------------------------
(: selection-basis-confidence (-> SelectionBasis Number))

(= (selection-basis-confidence human)      0.85)
(= (selection-basis-confidence human_link) 0.80)
(= (selection-basis-confidence functional) 0.75)
(= (selection-basis-confidence mammal)     0.65)
(= (selection-basis-confidence model)      0.50)
(= (selection-basis-confidence upstream)   0.40)
(= (selection-basis-confidence downstream) 0.40)
(= (selection-basis-confidence cell)       0.35)
(= (selection-basis-confidence putative)   0.25)