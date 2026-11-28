;; atlas_pathways.metta -- TEST FIXTURE (workstream C), not curated data.
;;
;; Source: synthetic, following docs/atlas_pln/CONTRACT.md "Chaining links". The real file is built by workstream A.
;; Signs are biologically plausible but the strengths are invented; every confidence equals
;; (evidence-confidence <category>) of the category named in the EffectSource sibling, and no confidence is 1.0.
;; References starting with "fixture:" are placeholders, not citations.

(MechanismPathway Mech_VascularAging Pathway_CholesterolSynthesis MappingHigh)
(MechanismPathway Mech_VascularAging Pathway_IL6Signaling MappingMedium)
(MechanismPathway Mech_Inflammation Pathway_NFKBSignaling MappingHigh)
(MechanismPathway Mech_Inflammation Pathway_IL6Signaling MappingHigh)
(MechanismPathway Mech_MetabolicAging Pathway_MTORSignaling MappingHigh)
(MechanismPathway Mech_MetabolicAging Pathway_AMPKSignaling MappingHigh)
(MechanismPathway Mech_CellularSenescence Pathway_BCL2Survival MappingMedium)

(GeneInPathway Gene_HMGCR Pathway_CholesterolSynthesis)
(GeneInPathway Gene_TUBB Pathway_NFKBSignaling)
(GeneInPathway Gene_PPARG Pathway_NFKBSignaling)
(GeneInPathway Gene_NLRP3 Pathway_IL6Signaling)
(GeneInPathway Gene_MTOR Pathway_MTORSignaling)
(GeneInPathway Gene_PRKAA1 Pathway_AMPKSignaling)
(GeneInPathway Gene_BCL2 Pathway_BCL2Survival)
(GeneInPathway Gene_PRKCA Pathway_NFKBSignaling)

;; gene -> pathway
(Effect Gene_HMGCR Pathway_CholesterolSynthesis Pos (stv 0.9 0.65))
(EffectSource Gene_HMGCR Pathway_CholesterolSynthesis ReviewRole "fixture:hmgcr-rate-limiting" AnimalStudies_Replicated)
(Effect Gene_TUBB Pathway_NFKBSignaling Pos (stv 0.5 0.35))
(EffectSource Gene_TUBB Pathway_NFKBSignaling ReviewRole "fixture:microtubule-inflammasome" InVitro)
(Effect Gene_PPARG Pathway_NFKBSignaling Neg (stv 0.6 0.35))
(EffectSource Gene_PPARG Pathway_NFKBSignaling ReviewRole "fixture:pparg-transrepression" InVitro)
(Effect Gene_NLRP3 Pathway_IL6Signaling Pos (stv 0.7 0.65))
(EffectSource Gene_NLRP3 Pathway_IL6Signaling ReviewRole "fixture:nlrp3-il1b-il6" AnimalStudies_Replicated)
(Effect Gene_MTOR Pathway_MTORSignaling Pos (stv 0.9 0.65))
(EffectSource Gene_MTOR Pathway_MTORSignaling ReviewRole "fixture:mtor-core-kinase" AnimalStudies_Replicated)
(Effect Gene_PRKAA1 Pathway_AMPKSignaling Pos (stv 0.9 0.65))
(EffectSource Gene_PRKAA1 Pathway_AMPKSignaling ReviewRole "fixture:ampk-catalytic-subunit" AnimalStudies_Replicated)
(Effect Gene_BCL2 Pathway_BCL2Survival Pos (stv 0.9 0.65))
(EffectSource Gene_BCL2 Pathway_BCL2Survival ReviewRole "fixture:bcl2-antiapoptotic" AnimalStudies_Replicated)

;; pathway -> mechanism
(Effect Pathway_CholesterolSynthesis Mech_VascularAging Pos (stv 0.7 0.65))
(EffectSource Pathway_CholesterolSynthesis Mech_VascularAging ReviewDirection "fixture:ldl-atherosclerosis" AnimalStudies_Replicated)
(Effect Pathway_NFKBSignaling Mech_Inflammation Pos (stv 0.8 0.65))
(EffectSource Pathway_NFKBSignaling Mech_Inflammation ReviewDirection "fixture:nfkb-inflammaging" AnimalStudies_Replicated)
(Effect Pathway_IL6Signaling Mech_Inflammation Pos (stv 0.7 0.65))
(EffectSource Pathway_IL6Signaling Mech_Inflammation ReviewDirection "fixture:il6-inflammaging" AnimalStudies_Replicated)
(Effect Pathway_IL6Signaling Mech_VascularAging Pos (stv 0.5 0.35))
(EffectSource Pathway_IL6Signaling Mech_VascularAging ReviewDirection "fixture:il6-endothelium" InVitro)
(Effect Pathway_MTORSignaling Mech_MetabolicAging Pos (stv 0.6 0.65))
(EffectSource Pathway_MTORSignaling Mech_MetabolicAging ReviewDirection "fixture:mtor-metabolic-aging" AnimalStudies_Replicated)
(Effect Pathway_AMPKSignaling Mech_MetabolicAging Neg (stv 0.6 0.65))
(EffectSource Pathway_AMPKSignaling Mech_MetabolicAging ReviewDirection "fixture:ampk-metabolic-aging" AnimalStudies_Replicated)
(Effect Pathway_BCL2Survival Mech_CellularSenescence Pos (stv 0.6 0.35))
(EffectSource Pathway_BCL2Survival Mech_CellularSenescence ReviewDirection "fixture:senescent-cell-survival" InVitro)

;; mechanism -> disease
(Effect Mech_VascularAging CardiovascularDisease Pos (stv 0.8 0.6))
(EffectSource Mech_VascularAging CardiovascularDisease ReviewDirection "fixture:vascular-aging-cvd" Epidemiological)
(Effect Mech_Inflammation CardiovascularDisease Pos (stv 0.7 0.6))
(EffectSource Mech_Inflammation CardiovascularDisease ReviewDirection "fixture:inflammation-cvd" Epidemiological)
(Effect Mech_MetabolicAging CoronaryHeartDisease Pos (stv 0.6 0.6))
(EffectSource Mech_MetabolicAging CoronaryHeartDisease ReviewDirection "fixture:metabolic-aging-chd" Epidemiological)
(Effect Mech_CellularSenescence CardiovascularDisease Pos (stv 0.6 0.6))
(EffectSource Mech_CellularSenescence CardiovascularDisease ReviewDirection "fixture:senescence-cvd" Epidemiological)
