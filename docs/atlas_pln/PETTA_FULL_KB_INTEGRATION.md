# Atlas integration with PeTTa and the full KB

17 December 2026 · Starting main revision `dc6e0a2` · Tested Atlas tree `87063d5`

## Result

The integration needed fixes. Once applied, all 35 cardiovascular requests reproduced the original branch's completion status and all 3,649 compound names, ranks and scores. One patient-risk regression appeared outside that comparison and passed after a type correction. The full repository suite and full historical backtest remain unverified.

## Branches

Each local branch below contains both its original remote tip and the starting main revision. The combined Atlas tree includes all nine tips.

| Branch | Integration result |
| --- | --- |
| atlas-pln-audit-risks | Resolved conflicts across the runtime, API, loading, safety and tests. Kept PeTTa and main's request protections. |
| atlas-pln-consolidated | Reconciled API and ranker changes and updated deployment instructions. |
| tv-policy-layer | Merged cleanly. Refreshed HTTP expectations for the new KB. |
| study-records | Merged cleanly. Offline consistency checks passed. |
| backtest | Merged cleanly. Changed the snapshot to include the full KB and keep withheld facts out of discovery. |
| trial-outcomes | Initial merge was clean. Kept both sets of tests when combining later backtest changes. |
| pettachainer-spike | Merged cleanly. The experimental chainer remains separate from production ranking. |
| example-pages | Merged cleanly. Refreshed recorded results and KB fingerprints. |
| example-pages-datasets | Merged cleanly. Updated the GenAge example to show which facts are readable. |

The separate `claude/atomspace-expansion-design` branch accepted main cleanly and adds design documents only. The independent `organize-metta-kb` directory reorganization is outside this integration.

## What broke and how it was fixed

- **Shared identifiers.** GenAge and DrugAge used GDF11 for different entities. The generated identifiers are now `Gene_GDF11` and `Intervention_GDF11`. The gene retains its reported symbol and compound lookup accepts GDF11.
- **Compound spelling.** DrugAge converts Greek α to ASCII alpha before sanitizing identifiers. Lookup accepts both spellings. Regenerate existing local files with `bash scripts/run_etl.sh` before serving.
- **Repeated effect.** Spermidine has the same encoded cardiovascular effect and truth value in two records (PMIDs 27841876 and 36249217). PeTTa loads one effect. The ranking trace retains both references and counts an identical citation once. Generated files keep one effect/source pair per paper so an evaluation can remove one paper independently. Distinct papers do not establish independent cohorts. Existing study grouping and scoring remain in force.
- **GrimAge.** Atlas classifies coronary heart disease and congestive heart failure as diseases. GrimAge also requires them to be outcomes. Declaring both roles restored patient risk and smoking-status responses.
- **Loading and evaluation.** The service loads the complete discovered KB, including 3,423 DrugAge rows in the tested build, once per table. Explicit evaluation manifests stay closed after filtering. Patient-specific filtering remains in place. GenAge records are accessible, but no ranking rule yet converts those observations into a score.

## Verification and remaining work

- Compared the unmodified `trial-outcomes` revision `6dd6feb` with the integrated tree using the same cardiovascular case generator and PeTTa. The comparison covered ranks and scores. Four HTTP fixtures needed new KB hashes and a source line correction. They matched after excluding timings and updating those expectations.
- The focused 400-test run passed 398 tests initially. Both snapshot failures passed on rerun. A wider run was interrupted after 830 passes and six failures because it was running earlier code. All six passed in the corrected 195-test run covering caller patients, full KB, safety and TV policy. Nine additional patient-stack checks passed. These runs overlap.
- All four generated example pages passed the build check. Offline study and trial checks passed, including 217 records across 205 trials. Offline checks do not verify quotes against the original publications.
- The rosuvastatin cardiovascular holdout produced no score for either sex after direct and related study links were removed. Run the complete backtest before publishing new evaluation metrics.
- Full KB loading increases memory and startup time. Deployment settings allow 2 GiB of PeTTa child growth per slot and 6 GiB for the two-slot pool. Compose configuration validated. Build the image and measure concurrent requests on the target host before deployment.
- Run the entire repository suite on the final tree before release. No deployment was performed.

## Focused reproduction

From a configured PeTTa checkout with the project dependencies installed, run

```bash
export PYTHONPATH="pln_chat:${PYTHONPATH}"
bash scripts/run_etl.sh
python -m pytest -q tests/test_atlas_full_kb.py tests/test_atlas_safety.py tests/test_tv_policy.py tests/test_caller_patients.py
python -m scripts.atlas.examples.build --check
python scripts/atlas/study_records.py check --offline
python scripts/atlas/trial_outcomes.py check --offline
```

Check for skipped PeTTa tests if the runtime or generated files are unavailable.
