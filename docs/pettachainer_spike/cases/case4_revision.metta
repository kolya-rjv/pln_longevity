; Case 4. Revision: two independent facts for one statement.
;
; Resveratrol in mice, two papers, as stored: (0.0, 0.90) and (0.1304, 0.90).
;
; Assumed here: the two papers are independent, so each fact gets its own
; proof name. (One name with two different values is rejected by
; compileadd.)
;
; Run through run_cases.sh, which prepends the import and the k setting.

!(compileadd case4 (: paper1 (ResveratrolExtendsMouseLifespan) (STV 0.0 0.90)))
!(compileadd case4 (: paper2 (ResveratrolExtendsMouseLifespan) (STV 0.1304 0.90)))

!(println! (ANS case4 ResveratrolExtendsMouseLifespan
              (collapse (query 100 case4 (: $prf (ResveratrolExtendsMouseLifespan) $tv)))))

; The merge formula called directly, without the chainer around it.
!(println! (ANS case4 merge-stvs (merge-stvs (STV 0.0 0.90) (STV 0.1304 0.90))))
