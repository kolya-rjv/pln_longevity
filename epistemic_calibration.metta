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
(= (evidence-confidence RCT_Human) 1.0)
(= (evidence-confidence ITP_Positive) 0.90)
(= (evidence-confidence ITP_Negative) 0.90)        ; High confidence in negative results too
(= (evidence-confidence MultipleHumanTrials) 0.85)
;; MendelianRandomization: a human genetic causal estimate (variants that shift a biomarker from conception, so
;; allocation is random with respect to confounders, as in a trial), reported per unit of the biomarker, usually pooled
;; over many cohorts (atlas biomarker layer, atlas_biomarkers_cvd.metta, data/atlas/biomarkers_cvd.json). 0.75 sits
;; between SingleHumanTrial (0.70) and MultipleHumanTrials (0.85): it is randomised, human and typically replicated over
;; consortia of tens of studies, so it is stronger than one trial; but it rests on untestable instrument assumptions (no
;; horizontal pleiotropy, no canalisation) and estimates a lifelong genetic exposure rather than the effect of lowering
;; the biomarker with an intervention, so it is weaker than replicated trials of the intervention itself. ONLY for an
;; MR estimate of a biomarker's effect on an outcome; never for a compound, and never for an observational association.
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