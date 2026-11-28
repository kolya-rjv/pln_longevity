;; atlas_compounds_cvd.metta -- TEST FIXTURE (workstream C), not curated data.
;;
;; Source: synthetic, following docs/atlas_pln/CONTRACT.md "Facts" and "Chaining links". The real file is built by
;; workstream B (scripts/atlas/build_compounds.py). Compound -> gene signs follow the ChEMBL action_type rule; the
;; strengths are invented; every confidence equals (evidence-confidence <category>) of the category in the sibling.
;; References starting with "fixture:" are placeholders, not citations.
;;
;; What each candidate exercises:
;;   Atorvastatin   approved; a mechanistic route plus a direct label route (stamp-disjoint: revised together)
;;   Rapamycin      geroprotector: DrugAge rows (atlas_drugage_rows.metta); its mechanism is relevant only for PC5M
;;   Colchicine     a diamond: two stamp-disjoint mechanistic routes, and a third that shares a link with each
;;   Rosiglitazone  a protective mechanistic route and a harmful direct route (CongestiveHeartFailure, a subtype)
;;   Navitoclax     its only route passes through Mech_CellularSenescence (relevant for PC3M or PC1M late only)
;;   Metformin      a route to a subtype (CoronaryHeartDisease) through Mech_MetabolicAging (PC5M)
;;   Tocopherol     an Effect that reaches no disease: no route
;;   IcosapentEthyl in the pool with no Effect at all

(CandidateFor CardiovascularDisease Atorvastatin)
(CandidateFor CardiovascularDisease Rapamycin)
(CandidateFor CardiovascularDisease Colchicine)
(CandidateFor CardiovascularDisease Rosiglitazone)
(CandidateFor CardiovascularDisease Navitoclax)
(CandidateFor CardiovascularDisease Metformin)
(CandidateFor CardiovascularDisease Tocopherol)
(CandidateFor CardiovascularDisease IcosapentEthyl)

(Approved Atorvastatin CardiovascularDisease)

;; compound -> gene (ChEMBL mechanism action_type)
(Effect Atorvastatin Gene_HMGCR Neg (stv 0.9 0.65))
(EffectSource Atorvastatin Gene_HMGCR ChEMBLMechanism "fixture:CHEMBL1487:INHIBITOR" AnimalStudies_Replicated)
(Effect Rapamycin Gene_MTOR Neg (stv 0.9 0.65))
(EffectSource Rapamycin Gene_MTOR ChEMBLMechanism "fixture:CHEMBL413:INHIBITOR" AnimalStudies_Replicated)
(Effect Colchicine Gene_TUBB Neg (stv 0.8 0.65))
(EffectSource Colchicine Gene_TUBB ChEMBLMechanism "fixture:CHEMBL107:INHIBITOR" AnimalStudies_Replicated)
(Effect Colchicine Gene_NLRP3 Neg (stv 0.5 0.35))
(EffectSource Colchicine Gene_NLRP3 ChEMBLMechanism "fixture:CHEMBL107:NEGATIVE MODULATOR" InVitro)
(Effect Rosiglitazone Gene_PPARG Pos (stv 0.9 0.65))
(EffectSource Rosiglitazone Gene_PPARG ChEMBLMechanism "fixture:CHEMBL121:AGONIST" AnimalStudies_Replicated)
(Effect Navitoclax Gene_BCL2 Neg (stv 0.9 0.65))
(EffectSource Navitoclax Gene_BCL2 ChEMBLMechanism "fixture:CHEMBL443684:INHIBITOR" AnimalStudies_Replicated)
(Effect Metformin Gene_PRKAA1 Pos (stv 0.7 0.35))
(EffectSource Metformin Gene_PRKAA1 ChEMBLMechanism "fixture:CHEMBL1431:ACTIVATOR" InVitro)
(Effect Tocopherol Gene_PRKCA Neg (stv 0.5 0.35))
(EffectSource Tocopherol Gene_PRKCA ChEMBLMechanism "fixture:CHEMBL47:INHIBITOR" InVitro)

;; compound -> disease (human evidence)
(Effect Atorvastatin CardiovascularDisease Neg (stv 0.6 0.85))
(EffectSource Atorvastatin CardiovascularDisease FDALabel "fixture:label-atorvastatin-cv-risk" MultipleHumanTrials)
(Effect Colchicine CardiovascularDisease Neg (stv 0.3 0.7))
(EffectSource Colchicine CardiovascularDisease PubMedRCT "fixture:colchicine-rct" SingleHumanTrial)
(Effect Rosiglitazone CongestiveHeartFailure Pos (stv 0.4 0.85))
(EffectSource Rosiglitazone CongestiveHeartFailure PubMedMetaAnalysis "fixture:rosiglitazone-heart-failure" MultipleHumanTrials)
