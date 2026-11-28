;; atlas_ranking.metta -- the read-out rule of the atlas ranker (docs/atlas_pln/CONTRACT.md, "Ranking").
;;
;; Loaded ONLY in core.pln_runner.ATLAS_STACK, on PeTTa with the pln chainer (POST /atlas/rank, core/atlas_ranker.py).
;; It is in no other stack and hyperon never loads it: it calls Truth_Revision and StampDisjoint of patham9's PLN
;; (vendor/pln_fork/lib_pln_restricted.metta), which the ranker loads into the same PeTTa child before calling these.
;;
;; What is here, and nothing else:
;;   * which mechanisms a request makes relevant (PCMechanism of its PC groups in its window);
;;   * which diseases count for a requested one (itself and its subtypes by Inheritance);
;;   * the candidate pool (CandidateFor) and whether the disease is a cause of death in a PC row (PCCauseOfDeath);
;;   * the combination of a candidate's routes of one sign: lib_pln's own Truth_Revision over stamp-disjoint routes,
;;     a route that shares a link (an evidence id) with one already taken being left out (StampDisjoint);
;;   * the score: s_Neg * c_Neg - s_Pos * c_Pos (the rank-score convention, pln_intervention_ranking.metta).
;; The routes themselves are conclusions of the pln chainer (PLN.Derive), handed in by core/atlas_ranker.py.

;; ALIS sends a disease label; this maps it to the knowledge base's symbol (contract extension: the label table).
(DiseaseLabel CardiovascularDisease "Cardiovascular disease including congestive cardiac failure")

(= (atlas-relevant-mechanism $s $pc $w)
   (match $s (PCMechanism $pc $w $m) $m))

(= (atlas-candidate $s $d)
   (match $s (CandidateFor $d $c) $c))

(= (atlas-cause-of-death $s $pc $w $d)
   (match $s (PCCauseOfDeath $pc $w $d) True))

(= (atlas-disease-label $s $label)
   (match $s (DiseaseLabel $d $label) $d))

;; the disease and its subtypes (Inheritance <subtype> <disease>), at most four levels down
(= (atlas-disease-target $s $d)
   (atlas-disease-target-depth $s $d 4))

(= (atlas-disease-target-depth $s $d $n)
   $d)

(= (atlas-disease-target-depth $s $d $n)
   (if (> $n 0)
       (let $sub (match $s (Inheritance $sub0 $d) $sub0)
            (atlas-disease-target-depth $s $sub (- $n 1)))
       (empty)))

;; Combine the routes of ONE sign. $routes is a tuple of (AtlasRoute <index> (stv s c) (<evidence ids>)), best first
;; (by s * c, the rank-score convention). Each route is revised into the accumulated conclusion with Truth_Revision when
;; its stamp is disjoint from the accumulated stamp, else left out (it shares a link with a route already taken, so it
;; is not independent evidence). The result is (AtlasCombined (stv s c) (<stamp>) (<indices of the routes taken>)).
(= (atlas-combine $routes)
   (if (== $routes ())
       AtlasNoConclusion
       (let* (((AtlasRoute $i $tv $stamp) (car-atom $routes))
              ($rest (cdr-atom $routes)))
             (atlas-combine-into (AtlasCombined $tv $stamp ($i)) $rest))))

(= (atlas-combine-into $acc $routes)
   (if (== $routes ())
       $acc
       (let* (((AtlasCombined $tv $stamp $used) $acc)
              ((AtlasRoute $i2 $tv2 $stamp2) (car-atom $routes))
              ($rest (cdr-atom $routes)))
             (if (StampDisjoint $stamp $stamp2)
                 (let* (($tv3 (Truth_Revision $tv $tv2))
                        ($stamp3 (StampConcat $stamp $stamp2))
                        ($used3 (cons-atom $i2 $used)))
                       (atlas-combine-into (AtlasCombined $tv3 $stamp3 $used3) $rest))
                 (atlas-combine-into $acc $rest)))))

;; The one read-out rule. A side with no conclusion is passed as (stv 0.0 0.0).
(= (atlas-score (stv $sn $cn) (stv $sp $cp))
   (- (* $sn $cn) (* $sp $cp)))
