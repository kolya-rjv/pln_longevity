# Suite triage · 18 December 2026

Tree examined: `9644be4` (main), with the PeTTa engine in `.petta/PeTTa` and the ETL output in `build/`.
The full run that day ended with 47 failed, 10 errors, 3,156 passed, 1 skipped. Nothing in the code or the tests was changed for this triage.

## Verdict

Two causes, behind 12 of the failures, are real changes in what the service answers on `main`. The other 35 failures and the 10 errors are stale tests, tests that assume `build/` is absent, timing bounds, and one run that was not reproduced.

1. **A ranking can list a compound twice.** Since the Atlas data files were loaded into the same knowledge base as the patient and chat rules, Metformin has two routes to coronary heart disease, and the ranking forms return one entry per route. This is on the default chainer and affects rankings for the built-in patients and for a caller's own patient. Each number is computed as designed; the duplicate entry and the changed order are new. It needs a decision before the patient ranking is shown again (group A).
2. **`(evidence-confidence RCT_Human)` no longer answers.** Commit B7 removed the equation and kept the declaration. The first few-shot example and the deployment smoke test in `pln_chat/API.md` both ask exactly this query (group B).

The LinAge2 forms, the diagnosis, the supplement plan and the risk forms are unchanged: 28 failures that look like LinAge2 defects come from one test helper that loads no rules, and all 76 tests behind it pass once the helper reads the right directories (group D).

One failure does come from the Atlas-tab commits of 18 December, contrary to the starting assumption: a test looks up the tab's click handler by a name that `a2de6cb` changed (group E). The earlier sample of 17 did not include it.

A separate observation needs a follow-up: three engine runs out of roughly 3,000 during this triage were killed at the 60-second deadline where the same query takes 7 seconds, each time while several engine processes ran at once (group C).

## What was run

- The seven named files and the one ontology test, on `9644be4` with `build/` present: 31 failed and 10 errors.
- All 46 test files that sort before `tests/test_patient_stack.py`, because only the last 40 lines of the full run were kept and the earlier failing ids had scrolled off. This found 16 more: 15 in `tests/test_linage2.py` and 1 in `tests/test_atlas_safety.py`. The known ontology test is the only other failure in those files; 43 of them pass.
- Together that is 47 failed and 10 errors, the totals of the full run. One of the 47, `test_a_reported_chd_changes_the_diagnosis_and_nothing_else`, failed once here under parallel load and never again (group C).
- The same tests in a second checkout without `build/`, and at earlier commits, to separate causes and find the introducing commit.
- Among those, `tests/test_api.py`, `tests/test_api_operations.py` and `tests/test_combined_app.py`: 51 passed. The earlier `run_inline() got multiple values for argument 'function'` breakage no longer happens.

Files that sort after `tests/test_runtime_grounding.py` were not run; the kept tail of the full run showed no failure in them.

## Groups, in the order they block deployment

| Group | Failures | Errors | Kind | Introduced by |
|---|---:|---:|---|---|
| A. Atlas data adds routes to the patient graph | 11 | 9 behind F | Changed answers on the default path, and stale goldens | `a083516` (17 Dec), on main through `9784088` |
| B. `RCT_Human` has no confidence | 1 | | Product defect | `13c046c` (B7, 18 Dec) |
| C. Engine run killed at the 60 s deadline | 1 | | Not reproduced; cause unknown | not established |
| D. LinAge2 test helper loads no rules | 28 | | Test defect | `c3b6a95` (6 Dec), on main through `c879295` (F2) |
| E. Atlas tab handler renamed | 1 | | Stale test | `a2de6cb` (18 Dec) |
| F. Tests that assume `build/` is absent or small | 5 | 10 | Environment assumption and timing bounds | full-KB loading (`162c4bb`, `0e30e85`, November); one also `a083516` |

### A. Atlas data adds routes to the patient graph

**Cause.** `full_kb_paths()` (`pln_chat/core/knowledge_base.py:74`) loads every `.metta` file in the repository root as well as `kb/` (`pln_chat/kb_layout.py:7`). The nine `atlas_*.metta` files are in the root, so their `Effect` facts are in the same space as the curated patient graph, and `infer` and `explain` chain through them. Before the merge the Atlas ranker loaded those files only for its own requests (`ATLAS_DATA_FILES` in `pln_chat/core/pln_runner.py`).

**What changed in the answers.** Among the 30 nodes of the curated patient graph there are 23 new derivations. 22 end in Atlas nodes (DasatinibPlusQuercetin to 14 target genes, Metformin to 7 Atlas nodes, Spermidine to CardiovascularDisease). One is a second route between two curated nodes:

| Route | Sign | Strength | Confidence |
|---|---|---:|---:|
| Metformin → InsulinResistance → FastingGlucose → CoronaryHeartDisease (curated) | Neg | 0.33 | 0.2685 |
| Metformin → Biomarker_HbA1c → CoronaryHeartDisease (`atlas_biomarkers_cvd.metta:117` and `:37`) | Neg | 0.25 | 0.4725 |

`score-candidate` (`kb/rules/pln_intervention_ranking.metta:61`) returns one scored entry per `infer` result, so a ranking against coronary heart disease now lists Metformin twice. On the default chainer, with `build/` present:

| Query | Recorded | Now |
|---|---|---|
| `rank-interventions` over the five-compound pool | Metformin, Berberine, D+Q, Fisetin, Spermidine | Metformin 0.118, Metformin 0.089, Berberine, D+Q, Fisetin, Spermidine |
| `rank-interventions-for-patient Patient001` | D+Q, Metformin, Berberine | D+Q, Metformin 0.118, Metformin 0.089, Berberine |
| `rank-interventions-for-patient Patient002` | Metformin 0.648, Berberine, D+Q | Metformin 0.678, Metformin 0.648, Berberine, D+Q |

A caller's own patient gets the same duplicate: the My Patient smoker example ranks Metformin 0.678, Metformin 0.648, Berberine, D+Q. Of the 32 recorded built-in patient cases only the three rankings differ. Diagnosis, observations, markers, supplements and risk are answered to the digit as recorded.

**Kind.** A change in product behaviour on the default path, which the goldens caught. The arithmetic of each route is as designed. The integration notes said this could happen (`docs/petta_migration/FULL_KB.md`: "More evidence can produce more inference routes").

**Introduced by.** `a083516`, "Merge PeTTa-only main into Atlas audit and load the application KB with distinct study support". The tests pass at both parents (`c0ac148` on the Atlas side, `dc6e0a2` on main) and fail at the merge. It is on main's first-parent line from `9784088`.

**Tests.** Four in `tests/test_patient_stack.py` (the three `_rank` goldens and the `Patient001` form), six in `tests/test_pln_chainer.py` (pinned orderings, composite goldens, the 32 built-in cases, the native-confidence control, `infer_and_explain_read_one_table` for both stacks) and the number-table test, whose pinned cost of 11 selections for D+Q is now 39; D+Q has 14 new outgoing links. Without `build/`, nine of the ten chainer setup errors of group F also fail here, on the 23 extra derivations.

**Recommended fix.** Decide which of two behaviours is wanted, then re-record the goldens once.
- Keep the Atlas facts out of the general chainer: load `atlas_*.metta` only for Atlas requests, as before the merge, or store Atlas links under their own predicate. The recorded answers then hold again with no re-recording. This is the smaller change and the one I would make before the next demonstration of the patient ranking.
- Or accept Atlas routes in the patient graph. Then the ranking must return one entry per candidate, which needs a rule for combining or choosing routes, and the patient-facing text needs names for Atlas nodes such as `Biomarker_HbA1c` and `Gene_ABL1`.

### B. `RCT_Human` has no confidence

**Cause.** `kb/rules/epistemic_calibration.metta:10` still declares `(: RCT_Human EvidenceCategory)`; the equation `(= (evidence-confidence RCT_Human) 1.0)` was replaced by a comment at line 30.

**Effect on the service.** Checked through `run_query` on `9644be4`:
- `!(evidence-confidence RCT_Human)` returns nothing. The first entry of `pln_chat/prompts/few_shot_examples.json` teaches the translator this query with the answer 1.0, and `pln_chat/API.md:74` gives it as the smoke test for a deployment.
- A caller fact written as `(Effect X Y Neg (stv 0.7 (evidence-confidence RCT_Human)))` is answered with the confidence left unevaluated: `(signed Neg (stv 0.7 (evidence-confidence RCT_Human)))`.
- `evidence_categories()` (`pln_chat/ontology/expansion_schema.py:92`) reads the declarations, so the paper expander still offers `RCT_Human`, first in its list.
- `(evidence-tier RCT_Human)` still answers `Tier1HighConfidence` (`kb/rules/pln_supplement_recommendation.metta:67`).

No curated, Atlas or generated fact uses the tier. Custom ontology files on the server were not checked.

**Kind.** Product defect, small.

**Introduced by.** `13c046c`, "Preserve study endpoints, comparators and CI coverage and retire unused certainty tier". That is B7, not B5 as first assumed. The test passes at `c05bb84` and fails at `13c046c`.

**Test.** `tests/test_ontology_expansion.py::test_the_evidence_category_enum_is_read_from_the_calibration_authority` (`KeyError: 'RCT_Human'` at line 308).

**Correction, 19 December.** The first recommendation below is wrong and was not followed. The equation was removed on purpose: `tests/test_atlas_compounds.py::test_no_production_tier_claims_certainty` holds that no tier has confidence 1.0, and restoring it breaks that test and two in `tests/test_atlas_ranker.py`. The few-shot example and the `API.md` smoke test now ask for `SingleHumanTrial`, and the ontology test accepts the declared category without a confidence. The rest of the retirement is open (action point G11).

**Recommended fix.** Restore the one equation now, which returns every caller to the previous behaviour. If the tier is to be retired, retire it everywhere in one change: the declaration, the few-shot example, `API.md`, `evidence-tier`, `HUMAN_TRIAL_CATEGORIES` in `pln_chat/core/atlas_ranker.py:105`, the wording in `pln_chat/core/atlas_explain.py:53` and the tests that name it. Before either, search the server's `pln_chat/ontology/metta_files/` for `RCT_Human`.

### C. Engine run killed at the 60 s deadline

**Observed.** Three runs ended with "PeTTa exceeded the 60 s deadline and was killed" or an empty answer where the same query takes about 7 seconds:
- `test_a_reported_chd_changes_the_diagnosis_and_nothing_else` (`tests/test_patient_stack.py:385`): the single-supplement query came back empty for one of the two patients it compares; the run's status was not captured. The test passed when rerun, and 24 direct repetitions of its queries all answered.
- `test_a_literal_source_derives_one_source_and_the_answer_equals_the_eager_table` (`tests/test_pln_fixes.py:308`), on the query `!(explain &self Ascr3 $x)`. Alone it takes 6.6 s.
- `test_the_no_false_chain_pairs_stay_empty` at `dc6e0a2` with `build/`; it passes on `9644be4`.

Each time five to eight engine processes were running at once on a 16-core machine with free memory. A replay of the per-node test outside pytest, 1,419 engine programs run seven at a time under the same load, had no such kill: every run took between 6.9 and 9.3 s.

**Kind.** Not established. The replay argues against plain starvation, since its workers ran under the same load without a kill. Python warns in the pytest runs that the test process forks while multi-threaded, which can deadlock a child; the replay's workers were single-threaded. That fits, and it is not proof. The service runs two engine workers; whether its own fork path is exposed in the same way was not checked.

**Recommended action.** Search the deployed server's log for "exceeded the 60 s deadline" since 17 December. If it appears on queries that normally finish in seconds, investigate the fork path before raising the timeout.

### D. LinAge2 test helper loads no rules

**Cause.** `_space` in `tests/test_linage2.py:364` keeps only files whose parent directory is the repository root, to leave out `build/`. After the knowledge base moved into `kb/`, that keeps the nine Atlas files and none of the rules, so `linage-scenarios-patient` and the other forms come back unevaluated. `tests/test_patient_tab.py:777` uses the same helper.

**Kind.** Test defect. With the filter changed in a scratch copy to keep the root and `kb/`, all 63 tests of `tests/test_linage2.py` and all 13 button tests pass, with `build/` present. The LinAge2 forms answer as before on main; these 28 tests have checked nothing since F2.

**Introduced by.** `c3b6a95`, "Organize the MeTTa knowledge base by role", which updated three other paths in the same file. The test already fails on that branch. It reached main with `c879295` (F2): passes at `4f04798`, fails at `c879295`.

**Tests.** 15 in `tests/test_linage2.py` and the 13 parameter sets of `test_a_linage2_button_is_offered_exactly_when_its_form_moves_or_answers`.

**Recommended fix.** One line: keep a path when it is in the root or under `kb/`.

### E. Atlas tab handler renamed

**Cause.** `tests/test_atlas_safety.py:666` finds the Atlas tab's click event by the name `on_rank`. `a2de6cb` wired the button to `on_rank_policy`, and `9644be4` to `_on_run` (`pln_chat/atlas_tab.py:456`).

**Kind.** Stale test. The request log's redaction is keyed by component, not by name. With only the name changed in a scratch copy, this test and the neighbouring test that checks no patient text reaches the log both pass.

**Introduced by.** `a2de6cb`, "Atlas tab: pick the rule set, k and two-arm counts". Passes at `b38aad9` and `81b5ba0`.

**Recommended fix.** Look the event up by its new name and send the seven inputs the button now has.

### F. Tests that assume `build/` is absent or small

These fail whenever `build/` is present. The first five rows also fail at `dc6e0a2`, before the Atlas integration, when run with today's `build/`; the last was not tried there. None shows a wrong answer.

| Test | Cause | Without `build/` |
|---|---|---|
| `tests/test_runtime_grounding.py::test_arguments_of_ordinary_ground_facts_are_known` | Line 80 asserts the registry does not know `SIRT1`; `build/genage_human_etl.metta:896` declares it. The registry reads `build/` by design (`pln_chat/api.py:276`). | passes |
| Ten setup errors in `tests/test_pln_chainer.py` (the `closures` fixture, line 985) | Under the opt-in chainer, DrugAge rows give Berberine one positive and one negative result with the same chain; the fixture keys results by chain. | nine fail on group A, one passes |
| `tests/test_pln_chainer.py::test_the_legacy_chainer_hangs_on_the_feedback_edge_and_the_pln_chainer_does_not` | Line 1093 bounds one program at 5,000 ms; on the full KB with `build/` it takes about 6,300 ms. | passes |
| `tests/test_patient_stack.py::test_the_single_supplement_form_costs_one_evaluation_not_two` | Line 355 bounds a ratio at 0.55; `build/` adds about 85 ms of evaluation to both forms. | passes, with less margin than before |
| `tests/test_petta_sandbox.py::test_the_review_reproduction_over_http_is_a_502_and_the_server_goes_on` | Line 1196 sets a 128 MB limit, and the follow-up `!(+ 1 2)` at line 1204 is stopped by it while the KB loads. | fails since `a083516`: the Atlas files raise the need to between 256 and 384 MB |
| `tests/test_pln_fixes.py::test_a_literal_source_derives_one_source_and_the_answer_equals_the_eager_table` | Line 308 runs one engine program per source node of the whole KB. With `build/` and Atlas that is 1,419 programs of about 6.6 s each, 2.6 hours, which is most of the suite's 3.5 hours. In this run it stopped after about 100 nodes at a deadline kill (group C). Replayed outside pytest, all 1,419 nodes give exactly the answers the test expects. | not run |

Evaluation time of the two supplement forms, best of four, in milliseconds:

| Tree | Plan | One supplement | Ratio |
|---|---:|---:|---:|
| `dc6e0a2` without `build/` | 40.5 | 16.1 | 0.40 |
| `9644be4` without `build/` | 49.7 | 24.5 | 0.49 |
| `dc6e0a2` with `build/` | 123.8 | 100.9 | 0.82 |
| `9644be4` with `build/` | 130.0 | 108.9 | 0.84 |

**Recommended fix.** Give these tests a fixed stack that does not depend on what is in `build/` (the curated files, or the curated files plus a small fixture), and raise the sandbox test's limit for its follow-up request. Run the per-node test over the curated graph's nodes only; that alone removes about 2.6 of the suite's 3.5 hours.

## Two facts for deployment that are not test failures

- **Memory.** A request as small as `!(+ 1 2)` needs between 1,024 and 1,280 MB of engine memory growth with `build/` on this machine, because every request loads the whole KB. The deployment default is 2,048 MB per engine process.
- **Latency.** For the same reason every engine request takes at least 6.3 s here with `build/`, and 2.2 s without. `docs/petta_migration/FULL_KB.md` measured 13.8 s to load on x86_64 Linux in November.

## Gaps

- The 47th failure of the full run is identified by count only. `test_a_reported_chd_changes_the_diagnosis_and_nothing_else` failed once here and makes the totals match; whether it is the one that failed in the full run was not observed.
- The per-node test of `tests/test_pln_fixes.py` was not run to completion under pytest with `build/`. Its assertions hold for all 1,419 nodes in the replay, so why it failed in the full run was not observed; a deadline kill of group C is the likely reason.
- Custom ontology files on the deployed server were not inspected for `RCT_Human`.
- Test files that sort after `tests/test_runtime_grounding.py` were not run.

## Complete list of failing ids

Run on `9644be4` with `build/` present. The group is in brackets.

`tests/test_atlas_safety.py` (1)
- `test_the_ui_logs_an_event_without_patient_data_as_sent_and_withholds_what_it_cannot_place` [E]

`tests/test_linage2.py` (15) [D]
- `test_the_decomposition_totals_reproduce_the_delta_exactly`
- `test_a_cause_is_credited_only_under_a_witness`
- `test_the_witness_reads_the_patients_own_values`
- `test_a_cause_reached_by_two_paths_is_one_cause`
- `test_the_hazard_is_the_fong_2025_hr_to_the_power_of_the_delta`
- `test_the_absolute_risk_yields_nothing_without_a_baseline`
- `test_the_smoking_counterfactual_is_gated_on_being_a_current_smoker`
- `test_metformin_reaches_the_witnessed_input_only`
- `test_an_edgeless_lever_is_omitted_and_a_pathless_one_is_zero`
- `test_the_scenarios_return_one_counterfactual_per_standing_lever`
- `test_the_grimage_layer_is_unchanged_inside_the_linage2_stack`
- `test_with_a_data_backed_baseline_the_risk_is_the_survival_form`
- `test_an_elevated_rdw_and_a_low_albumin_are_credited_to_inflammation_and_senescence`
- `test_a_positive_contribution_is_not_credited_without_the_patients_own_z`
- `test_the_rdw_and_albumin_levers_are_chronic_inflammations_and_share_its_years`

`tests/test_ontology_expansion.py` (1)
- `test_the_evidence_category_enum_is_read_from_the_calibration_authority` [B]

`tests/test_patient_stack.py` (6)
- `test_a_built_in_patient_is_answered_to_the_digit_as_it_was_recorded[Patient001_rank]` [A]
- `test_a_built_in_patient_is_answered_to_the_digit_as_it_was_recorded[Patient002_rank]` [A]
- `test_a_built_in_patient_is_answered_to_the_digit_as_it_was_recorded[Patient003_rank]` [A]
- `test_builtin_patient_forms_keep_their_recorded_answers[Patient001-…-Patient001_rank]` [A]
- `test_the_single_supplement_form_costs_one_evaluation_not_two` [F]
- `test_a_reported_chd_changes_the_diagnosis_and_nothing_else` [C], once

`tests/test_patient_tab.py` (13) [D]
- `test_a_linage2_button_is_offered_exactly_when_its_form_moves_or_answers` for `female_crp`, `healthy`, `male_crp_only`, `male_glucose_only`, `never_smoked_cotinine`, `old_witnessless_a`, `old_witnessless_b`, `six_labs`, `smoker_example`, `smoker_low_cotinine`, `smoker_zero_cotinine_but_crp`, `tg_only`, `witnessless_no_drivers`

`tests/test_petta_sandbox.py` (1)
- `test_the_review_reproduction_over_http_is_a_502_and_the_server_goes_on` [F]

`tests/test_pln_chainer.py` (7 failed, 10 errors)
- `test_the_legacy_chainer_hangs_on_the_feedback_edge_and_the_pln_chainer_does_not` [F]
- `test_infer_and_explain_read_one_table[patient]` [A]
- `test_infer_and_explain_read_one_table[linage2]` [A]
- `test_the_twelve_pinned_orderings_hold` [A]
- `test_the_composite_queries_under_pln_equal_the_pln_goldens_exactly` [A]
- `test_the_32_built_in_patient_cases_equal_the_pln_golden_exactly_and_the_legacy_recording_to_1e_12` [A]
- `test_native_confidence_flips_the_pinned_order_which_is_why_the_discount_is_the_default` [A]
- error: `test_gate_6a_every_pair_equals_the_legacy_chainer_in_sign_strength_confidence_and_chain` for `patient`, `linage2`, `generic`, `feedback` [F, then A]
- error: `test_gate_6a_the_pairs_equal_the_closure_hyperon_recorded` for `patient`, `linage2` [F, then A]
- error: `test_expected_pairs_in_all_and_one_result_per_connected_pair` [F, then A]
- error: `test_the_feedback_edge_terminates_with_the_old_answers_unchanged` [F, then A]
- error: `test_the_pln_closure_equals_the_pln_golden_exactly` [F, then A]
- error: `test_the_restricted_rules_conclude_nothing_outside_the_routes_of_the_graph` [F only]

`tests/test_pln_fixes.py` (1)
- `test_a_literal_source_derives_one_source_and_the_answer_equals_the_eager_table` [F, and C in this run]

`tests/test_pln_number_table.py` (1)
- `test_the_lanes_agree_where_they_must_and_differ_where_they_must_on_the_pinned_chain` [A]

`tests/test_runtime_grounding.py` (1)
- `test_arguments_of_ordinary_ground_facts_are_known` [F]

## Commits checked

Results without `build/`, on the tests named in each group.

| Commit | A | B | D | E | Sandbox 128 MB |
|---|---|---|---|---|---|
| `dc6e0a2` main before the Atlas integration | pass | pass | pass | | pass |
| `c0ac148` Atlas side before the merge | pass | | | | pass |
| `a083516` first merge of the two | fail | | | | fail |
| `9784088` | fail | pass | pass | | fail |
| `4f04798` Atlas integration baseline | fail | pass | pass | | fail |
| `c879295` F2 | fail | pass | fail | | fail |
| `c05bb84` B3 | | pass | fail | | |
| `13c046c` B7 | | fail | fail | | |
| `2b3325b` cutoff | fail | fail | fail | | fail |
| `b38aad9`, `81b5ba0` | | | | pass | |
| `a2de6cb` | | | | fail | |

## Reproduce

In a worktree, link `.petta`, `build` and `.venv` from the main checkout, then:

```bash
.venv/bin/python -m pytest tests/test_patient_stack.py tests/test_patient_tab.py tests/test_pln_chainer.py tests/test_pln_number_table.py tests/test_petta_sandbox.py tests/test_runtime_grounding.py tests/test_linage2.py tests/test_atlas_safety.py tests/test_ontology_expansion.py -q
```

`tests/test_pln_fixes.py` needs hours with `build/` present; deselect `test_a_literal_source_derives_one_source_and_the_answer_equals_the_eager_table` to run the rest in six minutes. For the comparison without `build/`, use a second worktree with only `.petta` and `.venv` linked.
