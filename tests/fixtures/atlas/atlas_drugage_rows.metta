;; atlas_drugage_rows.metta -- TEST FIXTURE (workstream C), not DrugAge data.
;;
;; Source: synthetic rows in the shape of the DrugAge ETL (build/drugage_etl.metta). The service selects the real rows
;; of the candidates with ontology.drugage_selector.build_drugage_slice; the tests pass this file as that source.
;; Two ITP rows from two papers (one significant, one not) and one mouse row: the paper-level fold pools them.

(InstanceOf AtlasFixtureRow_1 Experiment)
(UsesIntervention AtlasFixtureRow_1 Rapamycin)
(UsesSpecies AtlasFixtureRow_1 Mus_musculus)
(HasSex AtlasFixtureRow_1 Male)
(ReportedIn AtlasFixtureRow_1 PMID_FIXTURE_1)
(IsITPStudy AtlasFixtureRow_1)
(AvgLifespanChangePercent AtlasFixtureRow_1 9.0)
(AvgLifespanSignificance AtlasFixtureRow_1 Significant)

(InstanceOf AtlasFixtureRow_2 Experiment)
(UsesIntervention AtlasFixtureRow_2 Rapamycin)
(UsesSpecies AtlasFixtureRow_2 Mus_musculus)
(HasSex AtlasFixtureRow_2 Female)
(ReportedIn AtlasFixtureRow_2 PMID_FIXTURE_2)
(IsITPStudy AtlasFixtureRow_2)
(AvgLifespanChangePercent AtlasFixtureRow_2 14.0)
(AvgLifespanSignificance AtlasFixtureRow_2 Significant)

(InstanceOf AtlasFixtureRow_3 Experiment)
(UsesIntervention AtlasFixtureRow_3 Rapamycin)
(UsesSpecies AtlasFixtureRow_3 Mus_musculus)
(HasSex AtlasFixtureRow_3 Male)
(ReportedIn AtlasFixtureRow_3 PMID_FIXTURE_3)
(AvgLifespanChangePercent AtlasFixtureRow_3 5.0)
(AvgLifespanSignificance AtlasFixtureRow_3 NotSignificant)
