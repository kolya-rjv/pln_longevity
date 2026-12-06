;; atlas_safety.metta -- the patient-safety rules of the atlas ranker (docs/atlas_pln/CONTRACT.md, "Patient safety").
;;
;; Loaded ONLY when a POST /atlas/rank request carries a `patient` block, after atlas_ranking.metta, together with the
;; generated facts (atlas_safety_facts.metta, scripts/atlas/build_safety.py). It is in no other stack and hyperon never
;; loads it. A request without a patient loads neither file, so its knowledge base (and kb_version) is what it was.
;;
;; What is here, and nothing else:
;;   * the ONE severity table: a severity -> the strength of the finding on the harmful side, the evidence category its
;;     confidence is read from (epistemic_calibration.metta), and whether it blocks the item;
;;   * which candidates a patient fact triggers: a condition (a MeSH descriptor), a medication (an RxNorm ingredient,
;;     directly or through a class it belongs to), a lab value against a threshold, the age against a limit.
;; The patient's facts are never part of the loaded text: core/atlas_safety.py passes each one as the argument of a call
;; below, and reads back the candidates it triggers. The findings are then revised into each candidate's harmful side
;; with lib_pln's Truth_Revision (atlas-combine in atlas_ranking.metta), each with an evidence unit of its own (one per
;; contraindication relation, whichever way the patient reached it), and the side is read out by atlas-side-value: the
;; documented read-out rule, unchanged.

;; ------------------------------------------
;; The severity table (defined here only; core/atlas_safety.py reads it from the engine)
;; ------------------------------------------
;; (SafetyTier <strength> <evidence category of the confidence> <blocks the item>)
;;
;; Strength is how much harm the finding means for THIS patient, on the read-out's own scale, where 0.5 is the floor
;; "a typical proven effect" (an approval with no outcome ratio, the hazard-ratio rule at the median trial):
;;   Contraindicated 1.0  the label's CONTRAINDICATIONS section names the patient's condition, medication, lab range or
;;                        population: by its regulatory definition "the risk of use clearly outweighs any possible
;;                        therapeutic benefit" (21 CFR 201.57(c)(5)), the top of the scale. It also BLOCKS the item: the
;;                        item leaves the ranked list for the `blocked` section, with its score and this finding.
;;   BoxedWarning    0.75 the boxed warning names it: a risk "that may lead to death or serious injury"
;;                        (21 CFR 201.57(c)(1)) the label does not go as far as to contraindicate.
;;   Warning         0.5  a clinically significant risk stated without a size: NLM MED-RT lists the contraindication
;;                        and the current label's contraindications and boxed warning do not name it (the label may have
;;                        dropped it, or names only a qualified group, "strong CYP3A4 inhibitors", that a class
;;                        membership table cannot grade), or a curated label sentence says "not recommended" / "avoid".
;;                        It takes the floor, the same size an unrated approval takes on the protective side.
;;   DoseLimit       0.25 the label limits the dose at the patient's lab value or co-medication: usable, at a changed
;;                        dose.
;; 0.75 and 0.25 are the midpoints between the anchored tiers: an ordinal convention, not a measurement (owner decision,
;; CONTRACT.md "Patient safety").
;;
;; Confidence: every finding rests on the drug's FDA label review (or NLM's MED-RT, which indexes the same labels), the
;; same regulatory review and the same tier as the approval link an approved drug's protective side reads
;; (MultipleHumanTrials, 0.85). The severity carries what differs between findings; the weight of the source does not.
(= (atlas-safety-tier Contraindicated) (SafetyTier 1.0 MultipleHumanTrials True))
(= (atlas-safety-tier BoxedWarning) (SafetyTier 0.75 MultipleHumanTrials False))
(= (atlas-safety-tier Warning) (SafetyTier 0.5 MultipleHumanTrials False))
(= (atlas-safety-tier DoseLimit) (SafetyTier 0.25 MultipleHumanTrials False))

(= (atlas-safety-truth $sev)
   (let (SafetyTier $s $cat $b) (atlas-safety-tier $sev)
        (stv $s (evidence-confidence $cat))))

(= (atlas-safety-blocks $sev)
   (let (SafetyTier $s $cat $b) (atlas-safety-tier $sev) $b))

;; ------------------------------------------
;; Triggers: what one patient fact makes a finding of. Each answer is (AtlasSafety <candidate> <trigger> <severity> <unit>).
;; ------------------------------------------
;; A condition: (SafetyCondition <candidate> MeSH_<descriptor> <severity> <unit>). core/atlas_safety.py calls this with
;; the patient's descriptor and each of its MeSH ancestors (a contraindication in "Liver Diseases" covers "Liver
;; Cirrhosis"); pregnancy and breastfeeding are the descriptors Pregnancy (D011247) and Lactation (D007774).
(= (atlas-safety-condition $s $d)
   (match $s (SafetyCondition $c $d $sev $u) (AtlasSafety $c $d $sev $u)))

;; A medication: (SafetyDrug <candidate> <trigger> <severity> <unit>), the trigger the ingredient itself (Rx_<rxcui>) or
;; a class it belongs to (SafetyMember Rx_<rxcui> <class>).
(= (atlas-safety-medication $s $p)
   (match $s (SafetyDrug $c $p $sev $u) (AtlasSafety $c $p $sev $u)))

(= (atlas-safety-medication $s $p)
   (match $s (, (SafetyMember $p $k) (SafetyDrug $c $k $sev $u)) (AtlasSafety $c $k $sev $u)))

;; A lab value: (SafetyLab <candidate> <lab> <Below | AtMost | AtLeast | Above> <threshold> <severity> <unit>).
(= (atlas-safety-lab $s $lab $v)
   (let (SafetyLabRow $c $op $t $sev $u) (match $s (SafetyLab $c $lab $op $t $sev $u) (SafetyLabRow $c $op $t $sev $u))
        (if (atlas-safety-crosses $op $v $t) (AtlasSafety $c (Lab $lab $op $t) $sev $u) (empty))))

;; The age: (SafetyAge <candidate> <Below | AtMost | AtLeast | Above> <years> <severity> <unit>).
(= (atlas-safety-age $s $v)
   (let (SafetyAgeRow $c $op $t $sev $u) (match $s (SafetyAge $c $op $t $sev $u) (SafetyAgeRow $c $op $t $sev $u))
        (if (atlas-safety-crosses $op $v $t) (AtlasSafety $c (Age $op $t) $sev $u) (empty))))

(= (atlas-safety-crosses Below $v $t) (< $v $t))
(= (atlas-safety-crosses AtMost $v $t) (<= $v $t))
(= (atlas-safety-crosses AtLeast $v $t) (>= $v $t))
(= (atlas-safety-crosses Above $v $t) (> $v $t))
