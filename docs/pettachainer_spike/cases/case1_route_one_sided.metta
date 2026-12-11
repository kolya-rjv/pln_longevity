; Case 1. Two-link route, each rule stated on one side only.
;
; Our stored links (atlas_biomarkers_cvd.metta, lines 130 and 41):
;   (Effect Rosuvastatin Biomarker_LDLCholesterol Neg (stv 0.5 0.7))
;   (Effect Biomarker_LDLCholesterol CoronaryHeartDisease Pos (stv 0.5 0.75))
;
; Assumed here: the premise is certain, (STV 1.0 1.0); each link is read as
; P(consequent given antecedent); nothing is said about P(consequent given
; not antecedent); statements are propositions with no individual.
;
; Run through run_cases.sh, which prepends the import and the k setting.

!(compileadd case1 (: premise (TakesRosuvastatin) (STV 1.0 1.0)))
!(compileadd case1 (: statinLdl (Implication (TakesRosuvastatin) (LdlLowered)) (STV 0.5 0.70)))
!(compileadd case1 (: ldlChd (Implication (LdlLowered) (ChdRiskLowered)) (STV 0.5 0.75)))

!(println! (ANS case1 LdlLowered (collapse (query 100 case1 (: $prf (LdlLowered) $tv)))))
!(println! (ANS case1 ChdRiskLowered (collapse (query 100 case1 (: $prf (ChdRiskLowered) $tv)))))
