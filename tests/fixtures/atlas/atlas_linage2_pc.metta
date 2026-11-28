;; atlas_linage2_pc.metta -- TEST FIXTURE (workstream C), not curated data.
;;
;; Source: synthetic. Shaped like Fong et al. 2025 (LinAge2, npj Aging 11:29, PMC12019333), Supplementary Table 5,
;; following docs/atlas_pln/CONTRACT.md "Facts". The real file is built by workstream A
;; (scripts/atlas/build_pc_layer.py); this one exists so the ranker can be built and tested before it lands.
;; Rows are invented to exercise the ranker: relevance by PC group and by window, a subtype disease, a cause of death.

(PCGroupWindow PC1M EarlyWindow)
(PCGroupWindow PC1M LateWindow)
(PCGroupWindow PC5M EarlyWindow)
(PCGroupWindow PC3M EarlyWindow)
;; a row the table gives no window (workstream A's UnspecifiedWindow): it counts for either window
(PCGroupWindow PC33M UnspecifiedWindow)

(PCAssociatedDisease PC1M EarlyWindow CardiovascularDisease)
(PCAssociatedDisease PC1M LateWindow CardiovascularDisease)
(PCAssociatedDisease PC5M EarlyWindow CoronaryHeartDisease)
(PCAssociatedDisease PC3M EarlyWindow CardiovascularDisease)
(PCAssociatedDisease PC33M UnspecifiedWindow CardiovascularDisease)

;; the disease is a cause of death in this row (workstream A emits PCCauseOfDeath too; the ranker lets animal lifespan
;; evidence reach the score through Mortality only then)
(PCCauseOfDeath PC1M EarlyWindow CardiovascularDisease)

(PCMechanism PC1M EarlyWindow Mech_VascularAging)
(PCMechanism PC1M EarlyWindow Mech_Inflammation)
(PCMechanism PC1M LateWindow Mech_CellularSenescence)
(PCMechanism PC5M EarlyWindow Mech_MetabolicAging)
(PCMechanism PC3M EarlyWindow Mech_CellularSenescence)
(PCMechanism PC33M UnspecifiedWindow Mech_CellularSenescence)

(PCRecommends PC1M EarlyWindow Lifestyle_IncreaseExercise)
(PCRecommends PC1M LateWindow Lifestyle_QuitSmoking)
(PCRecommends PC5M EarlyWindow Lifestyle_ReduceCaloricIntake)
(PCScreening PC1M EarlyWindow Screening_CardiovascularDisease)

;; disease subtypes (an Effect into a subtype counts for the parent disease)
(Inheritance CoronaryHeartDisease CardiovascularDisease)
(Inheritance CongestiveHeartFailure CardiovascularDisease)
