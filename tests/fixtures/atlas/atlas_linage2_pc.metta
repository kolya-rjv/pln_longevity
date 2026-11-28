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

(PCAssociatedDisease PC1M EarlyWindow CardiovascularDisease)
(PCAssociatedDisease PC1M LateWindow CardiovascularDisease)
(PCAssociatedDisease PC5M EarlyWindow CoronaryHeartDisease)
(PCAssociatedDisease PC3M EarlyWindow CardiovascularDisease)

;; the disease is a cause of death in this row (contract extension proposed by workstream C: lets animal lifespan
;; evidence reach the score through Mortality)
(PCCauseOfDeath PC1M EarlyWindow CardiovascularDisease)

(PCMechanism PC1M EarlyWindow Mech_VascularAging)
(PCMechanism PC1M EarlyWindow Mech_Inflammation)
(PCMechanism PC1M LateWindow Mech_CellularSenescence)
(PCMechanism PC5M EarlyWindow Mech_MetabolicAging)
(PCMechanism PC3M EarlyWindow Mech_CellularSenescence)

(PCRecommends PC1M EarlyWindow Lifestyle_IncreaseExercise)
(PCRecommends PC1M LateWindow Lifestyle_QuitSmoking)
(PCRecommends PC5M EarlyWindow Lifestyle_ReduceCaloricIntake)

;; disease subtypes (an Effect into a subtype counts for the parent disease)
(Inheritance CoronaryHeartDisease CardiovascularDisease)
(Inheritance CongestiveHeartFailure CardiovascularDisease)
