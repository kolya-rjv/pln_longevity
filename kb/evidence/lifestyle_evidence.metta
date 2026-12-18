;; Smoking exposure evidence and a synthetic GrimAge patient.
;; The methylation surrogate contributes to the measured clock. The cessation
;; cohort measured cardiovascular events and supplies no GrimAge response size.

(Inheritance SmokingCessation Lifestyle)

;; SmokingPackYears is NOT new — grim_age_core.metta:110 already types it
;; (Inheritance SmokingPackYears ExposureBiomarker) as the biological quantity
;; DNAmPACKYRS is a surrogate for. This file only gives it edges.

(: JoehanesEtAl2016_SmokingEWAS Publication)
(PublicationTitle JoehanesEtAl2016_SmokingEWAS "Epigenetic Signatures of Cigarette Smoking")
(PublicationYear JoehanesEtAl2016_SmokingEWAS 2016)
(JournalName JoehanesEtAl2016_SmokingEWAS "Circulation: Cardiovascular Genetics")
(DOI JoehanesEtAl2016_SmokingEWAS "10.1161/CIRCGENETICS.116.001506")
(PubMedID JoehanesEtAl2016_SmokingEWAS "27651444")

(: DuncanEtAl2019_CessationCVD Publication)
(PublicationTitle DuncanEtAl2019_CessationCVD "Association of Smoking Cessation With Subsequent Risk of Cardiovascular Disease")
(PublicationYear DuncanEtAl2019_CessationCVD 2019)
(JournalName DuncanEtAl2019_CessationCVD "JAMA")
(DOI DuncanEtAl2019_CessationCVD "10.1001/jama.2019.10298")
(PubMedID DuncanEtAl2019_CessationCVD "31429895")

;; Joehanes et al. compared blood methylation in current, former and never
;; smokers across 16 cohorts. The 0.80 strength is a curated exposure-to-marker
;; prior. The study supplies no calibrated response of the GrimAge marker to quitting.
(Effect SmokingPackYears DNAmPACKYRS Pos
   (stv 0.80 (evidence-confidence Epidemiological)))
(SupportedByPublication SmokingPackYears JoehanesEtAl2016_SmokingEWAS)

(LeverRequiresSmoking SmokingCessation CurrentSmoker)
(GrimAgeEffectUnquantified SmokingCessation)
(SupportedByPublication SmokingCessation DuncanEtAl2019_CessationCVD)
(CessationCohortFinding DuncanEtAl2019_CessationCVD IncidentCardiovascularDisease
   HeavyEverSmokers QuitWithinFiveYears ContinuedSmoking (HazardRatio 0.61))
(Limitation SmokingCessation "The cardiovascular hazard ratio does not quantify a change in GrimAge or DNAmPACKYRS after quitting.")

;; Synthetic patient with an elevated smoking exposure marker.
(InstanceOf Patient003 PatientProfile)
(PatientAge     Patient003 64)          ; synthetic: puts him in the 60-69 male baseline band
(PatientSex     Patient003 Male)        ; synthetic
(PatientSmoking Patient003 CurrentSmoker); synthetic: ~30 pack-years, still smoking

(MeasuredZ Patient003 HorvathAgeAccel  0.1)   ; synthetic: first-gen clock ~ normal
(MeasuredZ Patient003 AgeAccelGrim     1.6)   ; synthetic: GrimAge elevated (the discordance again)
(MeasuredZ Patient003 DNAmPACKYRS      2.1)   ; synthetic: the smoking signature — strongly elevated
(MeasuredZ Patient003 DNAmPAI1         0.2)   ; synthetic: senescence markers NORMAL
(MeasuredZ Patient003 DNAmGDF15        0.3)   ; synthetic
(MeasuredZ Patient003 CRP              0.5)   ; synthetic: inflammation NORMAL
(MeasuredZ Patient003 FastingGlucose   0.4)   ; synthetic: metabolic axis NORMAL
