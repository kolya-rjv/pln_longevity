; Case 2. The route of case 1 with the "without" side of each rule stated.
;
; Assumed here: P(consequent given not antecedent) = 0.02, held as certain,
; (STV 0.02 1.0), on both rules. The 0.02 is a placeholder we chose; no
; source gives it. Everything else is as in case 1.
;
; Run through run_cases.sh, which prepends the import and the k setting.

!(compileadd case2 (: premise (TakesRosuvastatin) (STV 1.0 1.0)))
!(compileadd case2 (: statinLdl (Implication (TakesRosuvastatin) (LdlLowered))
                      (CTV (STV 0.5 0.70) (STV 0.02 1.0))))
!(compileadd case2 (: ldlChd (Implication (LdlLowered) (ChdRiskLowered))
                      (CTV (STV 0.5 0.75) (STV 0.02 1.0))))

!(println! (ANS case2 LdlLowered (collapse (query 100 case2 (: $prf (LdlLowered) $tv)))))
!(println! (ANS case2 ChdRiskLowered (collapse (query 100 case2 (: $prf (ChdRiskLowered) $tv)))))
