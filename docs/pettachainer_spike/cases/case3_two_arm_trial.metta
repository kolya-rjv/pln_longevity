; Case 3. A two-arm trial as one two-sided rule with counts.
;
; JUPITER (PMID 18997196): 142 primary events among 8,901 people on
; rosuvastatin, 251 among 8,901 on placebo. The per-arm counts are recalled
; from the paper and agree with the rates in its abstract; check them
; against the full text before quoting.
;
; "With" side: 142/8901. "Without" side: 251/8901. Each side's confidence
; is what 8,901 observations give at the current k: 8901/(8901 + k), which
; is what (count-confidence 8901.0) returns. The arithmetic is evaluated
; when the rule is added, so the same file serves both k values.
;
; Assumed here: one observation is one participant; the premise is certain.
;
; Run through run_cases.sh, which prepends the import and the k setting.

!(println! (ANS case3 inputs (with (/ 142.0 8901.0)) (without (/ 251.0 8901.0))
                             (confidence (count-confidence 8901.0))))

!(compileadd case3 (: premise (TakesRosuvastatin) (STV 1.0 1.0)))
!(compileadd case3 (: jupiter (Implication (TakesRosuvastatin) (PrimaryEvent))
                      (CTV (STV (/ 142.0 8901.0) (count-confidence 8901.0))
                           (STV (/ 251.0 8901.0) (count-confidence 8901.0)))))

!(println! (ANS case3 PrimaryEvent (collapse (query 100 case3 (: $prf (PrimaryEvent) $tv)))))

; The placebo arm, for the record: the same rule with the premise certainly false.
!(compileadd case3placebo (: premise (TakesRosuvastatin) (STV 0.0 1.0)))
!(compileadd case3placebo (: jupiter (Implication (TakesRosuvastatin) (PrimaryEvent))
                             (CTV (STV (/ 142.0 8901.0) (count-confidence 8901.0))
                                  (STV (/ 251.0 8901.0) (count-confidence 8901.0)))))

!(println! (ANS case3placebo PrimaryEvent
              (collapse (query 100 case3placebo (: $prf (PrimaryEvent) $tv)))))
