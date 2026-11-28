;; evidence_calibration.metta
;; Evidence -> PLN truth-value calibration layer.            [STUB / v0]
;;
;; Converts raw, source-faithful evidence records (EmpiricalAssociation,
;; and later DrugAge Experiment rows) into PLN truth values (stv s c):
;;   strength   s <- effect size + scale + direction
;;   confidence c <- evidence weight (study/species, p-value, sample size)
;;
;; Design rationale and open questions: docs/calibration_layer.md
;;
;; Load AFTER:
;;   system_types.metta
;;   logical_predicates.metta
;;   epistemic_calibration.metta        (provides evidence-confidence)
;;   grim_age_core.metta                (typing for predictors/outcomes)
;;   grim_age_lu2019_evidence.metta     (the records calibrated below)
;;
;; STATUS: design stub, verified against hyperon 0.2.10 (smoke tests at the
;; bottom; regression-guarded in tests/test_pln_deduction.py). Transforms are
;; deliberately coarse — do not treat the numbers as numerically validated; the
;; architecture is what is locked. The downstream deduction layer that consumes
;; these TVs lives in pln_deduction.metta.

;; ================================================================
;; 0. Input contract
;; ================================================================
;; Every calibratable record must declare an evidence category drawn from
;; epistemic_calibration's EvidenceCategory enumeration.
(: HasEvidenceCategory (-> EmpiricalAssociation EvidenceCategory Atom))

;; The Lu et al. (2019) GrimAge associations are meta-analytic human results.
;; Tagged additively here so the source evidence file stays untouched. A
;; dedicated MetaAnalysis_Human tier (~0.90) could be added to
;; epistemic_calibration later; for the stub we reuse MultipleHumanTrials (0.85).
(HasEvidenceCategory Lu2019_AgeAccelGrim_AllCauseMortality MultipleHumanTrials)
(HasEvidenceCategory Lu2019_AgeAccelGrim_CHD               MultipleHumanTrials)
(HasEvidenceCategory Lu2019_AgeAccelGrim_CHF               MultipleHumanTrials)
(HasEvidenceCategory Lu2019_DNAmPAI1_CHD                   MultipleHumanTrials)

;; ================================================================
;; 1. Field accessors — read a record's measurements out of a space
;; ================================================================
;; The space $s is passed in explicitly rather than hard-coding &self.
;; Under `import! &self`, a bare (match &self ...) inside this (imported)
;; module reads only THIS module's space, so cross-module reads of the
;; evidence records — which live in grim_age_lu2019_evidence — silently
;; return nothing. Callers pass the top-level &self, which holds every
;; imported atom. (Verified against hyperon 0.2.10; the deduction rule
;; will need the same treatment when it reads KB atoms.)
(= (ev-metric   $s $a) (match $s (EffectMetric        $a $m) $m))
(= (ev-value    $s $a) (match $s (EffectValue         $a $v) $v))
(= (ev-category $s $a) (match $s (HasEvidenceCategory $a $c) $c))

;; ================================================================
;; 2. Strength  <-  effect size + metric              [STUB: buckets]
;; ================================================================
;; A hazard ratio is in [0, inf), not a probability, so it must be squashed
;; into [0,1]. v0 buckets a per-unit HR into a coarse strength band. v1 (see
;; doc) should: use a smooth transform such as (- 1 (/ 1.0 $hr)) or a logistic
;; on log-HR; normalize by EffectScale (per-year vs per-SD); handle HR < 1
;; (protective) by direction.
(= (effect->strength "hazard_ratio" $hr)
   (if (> $hr 1.5) 0.70
       (if (> $hr 1.1) 0.60 0.50)))

;; ----------------------------------------------------------------
;; 2b. Strength  <-  an outcome trial's ratio, saturating   [atlas rule]
;; ----------------------------------------------------------------
;; Used by the atlas compound layer (scripts/atlas/build_compounds.py ->
;; atlas_compounds_cvd.metta) for a compound -> disease link graded by a trial's
;; PRIMARY-endpoint hazard ratio or relative risk. effect->strength above is left
;; untouched (the GrimAge stack and the hyperon goldens pin its buckets); its three
;; buckets tie most outcome trials (HR 0.67-0.91 all give 0.60).
;;   x = |ln ratio|          a protective ratio r and a harmful 1/r give the same x;
;;                           the direction is the link's sign (Neg / Pos), not s
;;   s = x / (x + k)         the saturating form of the DrugAge lifespan rule
;;                           (drugage_calibration.metta: s = |pct| / (|pct| + k))
;; k is the half-saturation point: a ratio with x = k gets s = 0.5. The atlas sets
;; k to the MEDIAN x over the approved drugs' primary-endpoint outcome ratios
;; (computed by the builder and written, with its derivation, into the generated
;; file), so a median-effect drug gets 0.5, exactly the floor a drug with no usable
;; trial keeps: the floor means "assume a typical proven effect".
;; Callers pass a ratio > 0 (log-math of 0 is -inf, of a negative NaN; the builder
;; refuses both before it gets here). ln is (log-math e $hr): hyperon 0.2.10 and
;; PeTTa both provide log-math, neither ln-math. Every intermediate goes through
;; let* so the grounded ops receive reduced numbers (as drugage-row-strength does).
(= (hr->strength-saturating $hr $k)
   (let* (($l   (log-math 2.718281828459045 $hr))
          ($m   (if (< $l 0.0) (- 0.0 $l) $l))
          ($den (+ $m $k)))
     (/ $m $den)))

;; ================================================================
;; 3. Confidence  <-  evidence weight     [reuses epistemic_calibration]
;; ================================================================
;; This is where "shown only in mice => weaker" lives: a non-human / lower-tier
;; category maps to a smaller evidence-confidence, so the link inherits lower c.
;; A p-value gate / sample-size term could be folded in later via (min ...).
(= (category->confidence $cat) (evidence-confidence $cat))

;; ================================================================
;; 4. The bridge: evidence record -> calibrated truth value
;; ================================================================
(= (calibrate-tv $s $a)
   (stv (effect->strength (ev-metric $s $a) (ev-value $s $a))
        (category->confidence (ev-category $s $a))))

;; ================================================================
;; 5. Storage convention is intentionally NOT committed here
;; ================================================================
;; `calibrate-tv` is a pure function of (space, record): call it wherever a TV
;; is needed, passing the space that holds the evidence atoms (normally &self).
;; Once the (not-yet-built) deduction rule fixes HOW it reads truth values, wrap
;; this to persist calibrated links using ONE convention (doc open-question #1):
;;
;;   (: (Predicts AgeAccelGrim AllCauseMortality)
;;      (calibrate-tv &self Lu2019_AgeAccelGrim_AllCauseMortality))    ; TV-as-type
;;
;;   (TruthValue (Predicts AgeAccelGrim AllCauseMortality)
;;      (calibrate-tv &self Lu2019_AgeAccelGrim_AllCauseMortality))    ; wrapper
;;
;; Picking one now would prejudge the deduction design, so the stub stops here.

;; ================================================================
;; 6. Smoke-test queries (verified, hyperon 0.2.10)
;; ================================================================
;; Load order: system_types logical_predicates epistemic_calibration
;;             grim_age_core grim_age_lu2019_evidence evidence_calibration
;; !(calibrate-tv &self Lu2019_AgeAccelGrim_AllCauseMortality)  ; HR 1.10 -> (stv 0.5 0.85)
;; !(calibrate-tv &self Lu2019_DNAmPAI1_CHD)                    ; HR 1.31 -> (stv 0.6 0.85)
