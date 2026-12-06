;; tests/fixtures/atlas/atlas_layers_risks.metta -- the fixture of the per-area layer file (atlas_layers_risks.metta,
;; scripts/atlas/build_risk_layers.py; docs/atlas_pln/CONTRACT.md, "Layers of the other risk areas").
;;
;; It holds no link on purpose: the fixture knowledge base pins the cardiovascular numbers of tests/test_atlas_ranker.py, and
;; a test that needs a per-area link appends it to a copy of this file (tests/test_atlas_risk_layers.py). The membership
;; fact below only shows the file's shape.
(GeneInPathway Gene_TNF Pathway_NFKBSignaling)
(GeneInPathwaySource Gene_TNF Pathway_NFKBSignaling Reactome "R-HSA-5357956")
