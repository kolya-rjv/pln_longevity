"""Blind comparison harness: the PLN atlas ranker against the ALIS atlas v2 ordering.

Workstream D of docs/atlas_pln/CONTRACT.md. Modules:

- cases:          the cases (risk area x sex x PC-group rows x windows) and their requests; cardiovascular
                  disease by default, any risk area of data/atlas/risk_areas.json on request
- kb:             a read-only index of the knowledge-base files the baseline needs
- baseline:       a re-implementation of ALIS atlas_v2.py's investigational and treatments orderings
- features:       per-candidate baseline features, taken from the ranker output plus the KB
- ranker_client:  one function that reaches the ranker (Python call, HTTP route, or fixture stand-in)
- arms:           the arms compared (PLN, atlas-v2 key, seeded random floor, LLM-only slot that is off)
- metrics:        Kendall tau, top-k overlap, rank changes
- checks:         known-answer checks stated in advance in docs/atlas_pln/eval/known_answers.json
- packet:         the blind clinician packet (HTML, CSV, rating sheet) and its separate key
- feedback:       the ALIS feedback-tool handoff JSON and the rating-to-review mapping
- run / report:   end-to-end run over all cases; REPORT.md generator (cardiovascular run) and
                  REPORT_RISK_AREAS.md generator (a run over several risk areas)
"""
