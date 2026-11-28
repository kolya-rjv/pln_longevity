;; atlas_ranking.metta -- the read-out rule of the atlas ranker (docs/atlas_pln/CONTRACT.md, "Ranking").
;;
;; Loaded ONLY in core.pln_runner.ATLAS_STACK, on PeTTa with the pln chainer (POST /atlas/rank, core/atlas_ranker.py).
;; It is in no other stack and hyperon never loads it: it calls Truth_Revision and StampDisjoint of patham9's PLN
;; (vendor/pln_fork/lib_pln_restricted.metta), which the ranker loads into the same PeTTa child before calling these.
;;
;; What is here, and nothing else:
;;   * which mechanisms a request makes relevant (PCMechanism of its PC groups in its window);
;;   * which biomarkers a request makes relevant (BiomarkerRelevance <biomarker> <condition>, the condition listed in the
;;     request's PC rows as a PCAssociatedDisease or a PCMechanism; atlas_biomarkers_cvd.metta);
;;   * which diseases count for a requested one (itself and its subtypes by Inheritance);
;;   * the candidate pool (CandidateFor) and whether the disease is a cause of death in a PC row (PCCauseOfDeath);
;;   * the combination of a candidate's routes of one sign: lib_pln's own Truth_Revision over stamp-disjoint routes,
;;     a route that shares an evidence unit (a link, or a study that two links restate: EvidenceId) with one already
;;     taken being left out (StampDisjoint);
;;   * the animal -> human translation hop a candidate's pooled DrugAge conclusion passes before it reaches Mortality;
;;   * the value of each side: the larger of its best single route's s * c and its revised conclusion's s * c, so that
;;     revising in a weaker route never takes a side below what its strongest route alone gives;
;;   * human null outcome evidence (HumanNull): a truth value of strength 0.0 at its tier's confidence, revised into each
;;     protective conclusion it is stamp-disjoint from (atlas-revise-nulls), so it can only lower the protective side;
;;   * the score: protective value - harmful value (the rank-score convention, strength times confidence,
;;     pln_intervention_ranking.metta).
;; The routes themselves are conclusions of the pln chainer (PLN.Derive), handed in by core/atlas_ranker.py.

;; ALIS sends a disease label; this maps it to the knowledge base's symbol (contract extension: the label table).
(DiseaseLabel CardiovascularDisease "Cardiovascular disease including congestive cardiac failure")

(= (atlas-relevant-mechanism $s $pc $w)
   (match $s (PCMechanism $pc $w $m) $m))

;; A biomarker counts for a request when the condition it defines (BiomarkerRelevance) is listed in a requested PC row:
;; as an associated disease (Hypertension for systolic blood pressure) or as a mechanism (Mech_Inflammation for IL-6
;; signalling). The facts and their definition sources are in atlas_biomarkers_cvd.metta.
(= (atlas-relevant-biomarker $s $pc $w)
   (match $s (, (BiomarkerRelevance $b $c) (PCAssociatedDisease $pc $w $c)) $b))

(= (atlas-relevant-biomarker $s $pc $w)
   (match $s (, (BiomarkerRelevance $b $c) (PCMechanism $pc $w $c)) $b))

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

;; Combine the routes of ONE sign. $routes is a tuple of (AtlasRoute <index> (stv s c) (<evidence units>)), best first
;; (by s * c, the rank-score convention). A route's evidence units are its links' evidence ids, two links that rest on one
;; study (EvidenceId <from> <to> "<study>") counting as one unit. Each route is revised into the accumulated conclusion
;; with Truth_Revision when its units are disjoint from the accumulated ones, else left out (it shares a link or a study
;; with a route already taken, so it is not independent evidence). The result is (AtlasCombined (stv s c) (<stamp>) (<indices of the routes taken>)).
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

;; The animal -> human translation hop. DrugAge measures lifespan in animals; pooling many papers raises the confidence
;; in that ANIMAL fact, and carrying it to human mortality is a separate, uncertain step. core/atlas_ranker.py chains a
;; candidate's pooled DrugAge conclusion as <candidate> -> AnimalLifespan, then this hop AnimalLifespan -> Lifespan
;; (Pos, strength 1.0, composed by the chainer with lib_pln's Modus Ponens like any other link), then the knowledge
;; base's own Lifespan -> Mortality (drugage_calibration.metta). Its confidence is a tier of the table, never a number
;; typed here: AnimalStudies_Replicated (0.65) when any of the candidate's DrugAge rows is in a vertebrate
;; (species_taxonomy.metta: Inheritance <species> Vertebrate), else AnimalStudies_Single (0.50), worm, fly and yeast
;; rows being further from a human than a mouse is.
(= (atlas-vertebrate-row? $s $c)
   (let $hits (collapse (match $s (, (UsesIntervention $row $c) (UsesSpecies $row $sp) (Inheritance $sp Vertebrate)) $row))
        (if (== $hits ()) False True)))

(= (atlas-translation-category $s $c)
   (if (atlas-vertebrate-row? $s $c) AnimalStudies_Replicated AnimalStudies_Single))

(= (atlas-translation $s $c)
   (let $cat (atlas-translation-category $s $c)
        (AtlasTranslation $cat (stv 1.0 (evidence-confidence $cat)))))

;; The value of one side (the read-out rule, docs/atlas_pln/CONTRACT.md "Ranking"): the larger of the best single route's
;; s * c and the revised conclusion's s * c. Truth_Revision gives a confidence-weighted mean of the strengths, so revising a
;; strong route with a weaker independent one can lower s * c; the best route bounds the side from below. A side with no
;; route is passed as (stv 0.0 0.0) twice.
(= (atlas-side-value (stv $sb $cb) (stv $sr $cr))
   (let* (($best (* $sb $cb))
          ($revised (* $sr $cr)))
         (if (> $revised $best) $revised $best)))

;; Human null outcome evidence (2026-11-29, workstream G). (HumanNull <compound> <disease> "<pmid>" <tier>) records a human
;; outcome study of the compound that found no effect on the disease (atlas_compounds_cvd.metta: a null gives this fact and
;; no link). It is evidence that the effect is near zero: a truth value on the PROTECTIVE side, strength 0.0 at the
;; confidence of its tier (the tier table, never a number typed here; a tier at confidence 1.0 is refused by
;; core/atlas_ranker.py, as rule 5 refuses such a link). Its evidence unit is its own (its PMID), shared only with a link
;; that rests on the same study, so it is stamp-disjoint from every route except one built on that trial.
(= (atlas-human-null $s $c $d)
   (match $s (HumanNull $c $d $pmid $tier) (AtlasNull $pmid $tier)))

(= (atlas-null-truth $tier)
   (stv 0.0 (evidence-confidence $tier)))

;; Revise a supportive conclusion (AtlasCombined (stv s c) (<stamp>) (<indices>)) with a candidate's nulls, a tuple of
;; (AtlasNull <index> <tier> (<evidence units>)), with lib_pln's own Truth_Revision through atlas-combine-into: a null that
;; shares a unit with the conclusion (the same trial) is left out, every other one is revised in. Strength 0.0 makes the
;; result's s * c = s * w / (w + w_null + 1) (w = c / (1 - c)), below the conclusion's s * w / (w + 1): a null only lowers.
(= (atlas-revise-nulls $acc $nulls)
   (if (== $nulls ())
       $acc
       (let* (((AtlasNull $i $tier $stamp) (car-atom $nulls))
              ($rest (cdr-atom $nulls))
              ($tv (atlas-null-truth $tier))
              ($acc2 (atlas-combine-into $acc ((AtlasRoute $i $tv $stamp)))))
             (atlas-revise-nulls $acc2 $rest))))

;; The one read-out rule: protective value - harmful value.
(= (atlas-score $protective $harmful)
   (- $protective $harmful))
