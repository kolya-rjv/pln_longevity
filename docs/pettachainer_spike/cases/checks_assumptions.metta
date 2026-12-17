; Checks on what cases 1 to 4 assume. Each changes one thing in case 1
; (or case 2 for checkF) and asks again. None of these are inputs we store.
;
; Run through run_cases.sh, which prepends the import and the k setting.

; checkA. Rules over an individual ($x), one person in the knowledge base.
; This is the form PeTTaChainer's own examples use.
!(compileadd checkA (: premise (TakesRosuvastatin p1) (STV 1.0 1.0)))
!(compileadd checkA (: statinLdl (Implication (TakesRosuvastatin $x) (LdlLowered $x)) (STV 0.5 0.70)))
!(compileadd checkA (: ldlChd (Implication (LdlLowered $x) (ChdRiskLowered $x)) (STV 0.5 0.75)))
!(println! (ANS checkA ChdRiskLowered (collapse (query 100 checkA (: $prf (ChdRiskLowered p1) $tv)))))

; checkB. No stored premise: ask for the route as a rule of its own.
!(compileadd checkB (: statinLdl (Implication (TakesRosuvastatin) (LdlLowered)) (STV 0.5 0.70)))
!(compileadd checkB (: ldlChd (Implication (LdlLowered) (ChdRiskLowered)) (STV 0.5 0.75)))
!(println! (ANS checkB route-as-rule
              (collapse (query 100 checkB (: $prf (Implication (TakesRosuvastatin) (ChdRiskLowered)) $tv)))))

; checkC. The two conclusions declared complete: only these rules can make
; them true. The declaration comes before the knowledge, as the API asks.
!(set-complete-predicate checkC LdlLowered)
!(set-complete-predicate checkC ChdRiskLowered)
!(compileadd checkC (: premise (TakesRosuvastatin) (STV 1.0 1.0)))
!(compileadd checkC (: statinLdl (Implication (TakesRosuvastatin) (LdlLowered)) (STV 0.5 0.70)))
!(compileadd checkC (: ldlChd (Implication (LdlLowered) (ChdRiskLowered)) (STV 0.5 0.75)))
!(println! (ANS checkC ChdRiskLowered (collapse (query 100 checkC (: $prf (ChdRiskLowered) $tv)))))

; checkD. As checkA, plus four other people whose three statements are
; stored. The population is made up, to show the mechanism: none of the four
; takes the drug, and one of them (p4) has both conclusions true.
!(compileadd checkD (: statinLdl (Implication (TakesRosuvastatin $x) (LdlLowered $x)) (STV 0.5 0.70)))
!(compileadd checkD (: ldlChd (Implication (LdlLowered $x) (ChdRiskLowered $x)) (STV 0.5 0.75)))
!(compileadd checkD (: t1 (TakesRosuvastatin p1) (STV 1.0 1.0)))
!(compileadd checkD (: t2 (TakesRosuvastatin p2) (STV 0.0 1.0)))
!(compileadd checkD (: t3 (TakesRosuvastatin p3) (STV 0.0 1.0)))
!(compileadd checkD (: t4 (TakesRosuvastatin p4) (STV 0.0 1.0)))
!(compileadd checkD (: t5 (TakesRosuvastatin p5) (STV 0.0 1.0)))
!(compileadd checkD (: l2 (LdlLowered p2) (STV 0.0 1.0)))
!(compileadd checkD (: l3 (LdlLowered p3) (STV 0.0 1.0)))
!(compileadd checkD (: l4 (LdlLowered p4) (STV 1.0 1.0)))
!(compileadd checkD (: l5 (LdlLowered p5) (STV 0.0 1.0)))
!(compileadd checkD (: c2 (ChdRiskLowered p2) (STV 0.0 1.0)))
!(compileadd checkD (: c3 (ChdRiskLowered p3) (STV 0.0 1.0)))
!(compileadd checkD (: c4 (ChdRiskLowered p4) (STV 1.0 1.0)))
!(compileadd checkD (: c5 (ChdRiskLowered p5) (STV 0.0 1.0)))
!(println! (ANS checkD ChdRiskLowered (collapse (query 200 checkD (: $prf (ChdRiskLowered p1) $tv)))))
!(println! (ANS checkD base-rates
              (TakesRosuvastatin (cached-base-rate checkD (TakesRosuvastatin $x)))
              (LdlLowered (cached-base-rate checkD (LdlLowered $x)))
              (ChdRiskLowered (cached-base-rate checkD (ChdRiskLowered $x)))))

; checkE. The premise stored below certainty.
!(compileadd checkE (: premise (TakesRosuvastatin) (STV 1.0 0.9)))
!(compileadd checkE (: statinLdl (Implication (TakesRosuvastatin) (LdlLowered)) (STV 0.5 0.70)))
!(compileadd checkE (: ldlChd (Implication (LdlLowered) (ChdRiskLowered)) (STV 0.5 0.75)))
!(println! (ANS checkE ChdRiskLowered (collapse (query 100 checkE (: $prf (ChdRiskLowered) $tv)))))

; checkF. Two derived routes to one conclusion: do they merge as the stored
; facts of case 4 do? Two certain premises, two two-sided rules.
!(compileadd checkF (: premiseA (RouteA) (STV 1.0 1.0)))
!(compileadd checkF (: premiseB (RouteB) (STV 1.0 1.0)))
!(compileadd checkF (: ruleA (Implication (RouteA) (Outcome)) (CTV (STV 0.5 0.70) (STV 0.02 1.0))))
!(compileadd checkF (: ruleB (Implication (RouteB) (Outcome)) (CTV (STV 0.5 0.75) (STV 0.02 1.0))))
!(println! (ANS checkF Outcome (collapse (query 100 checkF (: $prf (Outcome) $tv)))))

; checkH. Case 2's route plus a direct rule from the same premise to the same
; conclusion. The direct rule's values are made up for the check.
!(compileadd checkH (: premise (TakesRosuvastatin) (STV 1.0 1.0)))
!(compileadd checkH (: statinLdl (Implication (TakesRosuvastatin) (LdlLowered))
                       (CTV (STV 0.5 0.70) (STV 0.02 1.0))))
!(compileadd checkH (: ldlChd (Implication (LdlLowered) (ChdRiskLowered))
                       (CTV (STV 0.5 0.75) (STV 0.02 1.0))))
!(compileadd checkH (: direct (Implication (TakesRosuvastatin) (ChdRiskLowered))
                       (CTV (STV 0.8 0.85) (STV 0.02 1.0))))
!(println! (ANS checkH ChdRiskLowered (collapse (query 200 checkH (: $prf (ChdRiskLowered) $tv)))))

; checkG. Case 1 at a small and a large search budget.
!(compileadd checkG (: premise (TakesRosuvastatin) (STV 1.0 1.0)))
!(compileadd checkG (: statinLdl (Implication (TakesRosuvastatin) (LdlLowered)) (STV 0.5 0.70)))
!(compileadd checkG (: ldlChd (Implication (LdlLowered) (ChdRiskLowered)) (STV 0.5 0.75)))
!(println! (ANS checkG steps-2 (collapse (query 2 checkG (: $prf (ChdRiskLowered) $tv)))))
!(println! (ANS checkG steps-5000 (collapse (query 5000 checkG (: $prf (ChdRiskLowered) $tv)))))
