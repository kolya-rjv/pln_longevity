# PLN confidence: unified action points

**As of 19 December 2026, after the call and eleven follow-up sessions.** This list is the 11 December list plus what the 18 December call added (the Fibonacci step: list N + call N+1). It replaces `HANDOFF_2026-12-18.md` as the place to look for what is open.

- **From the 11 December list (31 items):** 18 complete (F4 since 19 December), 4 implemented with decisions open, 9 open. Every part of those that an agent could do without a decision is done.
- **From the 18 December call and its follow-up sessions (14 items, G1–G14):** 7 complete (G1, G2, G5, G8, G9, G11, G12), 2 built with a decision open (G3 design, G13 behind a switch), 5 open.
- **Next call:** not scheduled; the group is off for two weeks, so probably 8 January 2027.

The four technical questions prepared for the PLN team were not raised on 18 December, so the five joint decisions are all still open.

## Running an agent on an item

The briefs that were here have all been run. This section stays as the common ground for any new brief written from this list:

- **Start from `origin/main`**, on a branch `action-points/<id>-<slug>`. Commit there. Do not push and do not merge.
- **Engine.** `/atlas/rank` and the engine tests need two git-ignored directories: `.petta/PeTTa` (`bash scripts/setup_petta.sh`) and `build/` (`PYTHON=.venv/bin/python bash scripts/run_etl.sh`). In a worktree, symlink both from the main checkout instead of rebuilding.
- **Tests.** Run only the test files the change touches. The full suite takes 3.5 hours with the engine, about 2.6 of them in one test of `tests/test_pln_fixes.py`, and had 57 failures on 18 December, each explained in `SUITE_TRIAGE_2026-12-18.md`. After G11 and G12 the known failures are the group A goldens, which wait for G10. Never run it in the foreground.
- **Numbers.** Every figure in a page or report comes from code or a recorded response, not typed by hand. `scripts/atlas/examples/` shows the pattern (`--check` regenerates byte for byte).
- **No default changes.** New scoring stays opt-in until the decision it depends on is recorded here.
- **A change to any `.metta` file changes the knowledge-base version.** Recordings store it: re-record the example pages (`python -m scripts.atlas.examples.record`, `record_genage`, then `build`), the link-types page (`scripts/atlas/link_types.py --record`, from `pln_chat/`), and replace the digest in `tests/fixtures/atlas/no_patient_responses_4023917.json`. Check that nothing but the version changed.
- **No paid API calls** and no message sent to a person. Draft the message and stop.

Items that touch the same files must not run at the same time; give each brief a line saying which files it touches.

## Status at a glance

| ID | Item | From | Status | Waiting on |
|---|---|---|---|---|
| A1–A6 | Worked examples, chainer comparison, generator | 11 Dec | Done | |
| A7 | Ontology-then-parsing example | 11 Dec | Open | Abdu |
| B1 | Agree the study record | 11 Dec | Open | Decisions 1–4 |
| B2 | Study sizes for the human links | 11 Dec | Done | |
| B3 | Signed DrugAge pooling | 11 Dec | Opt-in, open; ITP sizes read | Decisions 2–4; 26 rows need the supplements |
| B4 | Common database valuation | 11 Dec | Opt-in, open | Decisions 3–4 |
| B5 | Configurable reliability | 11 Dec | Opt-in, open | Decision 3 |
| B6 | Two-arm trials as two-sided rules | 11 Dec | Done | |
| B7 | Evidence attribution corrections | 11 Dec | Applied, open; sources checked | Decision 1, then the regrades |
| C1–C3 | Truth-value policy layer and report | 11 Dec | Done | |
| D1–D4 | Trial outcomes and backtest | 11 Dec | Done | |
| D5 | Decide what the backtest result changes | 11 Dec | Open, inventory done | Decision 5 |
| E1–E3 | Hypothesis generation | 11 Dec | E1 done; E2, E3 open | Decision 5 |
| F1 | Show the atlas at the call | 11 Dec | Done 18 Dec | |
| F2 | KB layout and Atlas integration | 11 Dec | Done | |
| F3 | ALIS draft PR | 11 Dec | Open | Hedra |
| F4 | PeTTaChainer in our PeTTa runtime | 11 Dec | Done 19 Dec, opt-in | Linux and Docker untested; Roman's answers |
| F5 | Abdu's triples as ledger records | 11 Dec | Open | B1, Abdu |
| F6 | Confirm the ALIS database list | 11 Dec | Open | Hedra |
| G1 | PLN statements and trace in the Atlas tab | 18 Dec | Done 18 Dec | Redeploy (G7) |
| G2 | Compare traces across rule sets and sexes | 18 Dec | Done 18 Dec | |
| G3 | Validate on held-out NHANES patients | 18 Dec | Design done, open | Igor and Nikolai: is it worth two weeks; Michael |
| G4 | Clarifications to the PLN team | 18 Dec | Open | Nikolai |
| G5 | Note on our link types | 18 Dec | Done 18 Dec | |
| G6 | Questions for Roman | 18 Dec | Open | Nikolai, Roman |
| G7 | Redeploy `main`; name `markdown-it-py` | 18 Dec | Open | Igor |
| G8 | Triage the 57 failing tests | 18 Dec | Done 18 Dec | |
| G9 | Atlas tab: explain the PC groups | 18 Dec | Done 19 Dec | Redeploy (G7) |
| G10 | Atlas facts in the patient knowledge base | Triage | Open | Igor and Nikolai, then agent |
| G11 | Stale pointers to the retired `RCT_Human` tier | Triage | Done 19 Dec | |
| G12 | Repair the stale and environment-bound tests | Triage | Done 19 Dec | |
| G13 | One study id, two spellings | G2, G5 | Built, switch off | Decision 2 |
| G14 | Engine runs killed at the 60 s deadline | Triage | Open | Igor (server log) |

## What the 18 December call added

The demo showed the Atlas tab with the rule-set picker. Nil, Jonathan and Michael all asked to see the reasoning itself. Michael, who knows the domain, said the cardiovascular list looks right (statins, calcium channel blockers, beta blockers). Roman and Hedra were absent.

**G1. PLN statements and trace in the Atlas tab. Done.** Each compound's block now shows its stored `Effect` links, the `Implication` the chainer reasons on, every route with its truth value, both conclusions with the score, and the chainer's trace. The tables and blocks follow the picked rule set, with today's rank beside each. Commits `cf19c70`, `3669a2c`, `9644be4`. Found on the way: `tv_two_sided` matched no link on a real ranking, fixed in `81b5ba0`.

**G2. Compare traces across rule sets and sexes. Done.** The answer to Michael's question is that the stable top is not robustness. Over the 35 cardiovascular cases, all 350 top-10 places are read from one direct compound-to-disease link, and a one-link route has the same truth value under every rule set. Multi-link routes are counted and never outweigh the direct link of the same item. The rule sets do reorder the investigational list, where few items have a direct link. Report: `eval/TRACE_COMPARISON.md`.

**G3. Validate on held-out NHANES patients. Design done.** The verdict is that NHANES death records can test the table that maps PC groups to causes of death, and the clock on 2003–2004 participants it was not fitted to. They cannot test the intervention ranking: drug use against mortality is confounded by indication. The estimate is 10 to 12 working days, and no NHANES microdata is on this machine. Section 9 of `NHANES_VALIDATION_DESIGN.md` lists five decisions, and a question to Michael about what he meant is drafted there, not sent.

**G4. Clarifications to the PLN team.** Five things need a follow-up note, with the Atlas tab link once G7 is done:

1. Harmful is not the complement of protective. They are two conclusions from routes of opposite sign, each with its own truth value.
2. Double counting is guarded against by design: every link names its study, and routes that share a study are not merged. DrugAge holds animal lifespan experiments only, so no human trial is in it. The guard had one gap (G13): a paper cited by both an Atlas link and a DrugAge row was not recognised as one study. It is one paper and one compound, spermidine, whose score moves by 0.02; the fix is built and waits for decision 2.
3. DrugAge-heavy compounds rise at k = 1 because many papers pool, not because strains or doses count separately. Rows of one paper count once.
4. The engine is PeTTa with the lib_pln-based chainer. Roman's rules are his formulas ported to Python and applied to the same routes. Since F4, PeTTaChainer itself can value the same routes behind an opt-in setting, and the port matches it to rounding; route search and the merging of routes remain ours.
5. "The ranking barely changes" is not evidence that the rule sets agree (G2). For approved drugs they are never asked to disagree, because one direct link decides each score.

People to tag: Nil Geisweiller, Jonathan Warrell, Michael Duncan, Matthew Ikle, Roman Treutlein, Kennedy Schaal, Igor Yi.

**G5. Note on our link types. Done.** `LINK_TYPES.md` is generated from the knowledge base and one recorded request. The Atlas files store 1,376 `Effect` links in seven from-to kinds; an eighth, compound to animal lifespan, is built from DrugAge rows at request time. 803 of the 1,376 (58%) carry the floor strength 0.5, which bears on decision 4. Inside a derivation only modus ponens and not-elimination fire; revision is applied afterwards. The recorded request has no route through a mechanism. The library's formulas were not compared with the PLN book.

**G6. Questions for Roman.** Two from Jonathan on the call, added to the list in `docs/pettachainer_spike/RESULTS.md`: is the chainer's result the same on every run of the same atomspace, and is revision independent of the order in which routes are merged? Nil expects yes to convergence and was not sure about either.

**G7. Redeploy `main`.** The server shown on the call predates the trace work. After pulling, restart it. `markdown-it-py` renders the trace; it is pinned in `deploy/constraints.txt` and arrives with Gradio, but `pln_chat/requirements.txt` does not name it. Add the line.

**G8. Triage the 57 failing tests. Done.** `SUITE_TRIAGE_2026-12-18.md` explains all 47 failures and 10 errors. Twelve failures are two real changes in what `main` answers (G10, G11). The other 35 failures and the 10 errors are tests that are stale or assume `build/` is absent (G12), and one run that could not be reproduced (G14). The earlier breakage of `tests/test_api.py` is gone.

**G9. Atlas tab: explain the PC groups. Done.** The dropdown shows each group with the mechanisms its rows list, for example `PC1M — Vascular aging, Metabolic aging, Inflammation, Neurodegeneration`, and after a ranking the status names the mechanisms and biomarkers the chosen groups made relevant. Checked in the browser. Three groups (PC42M, PC22F, PC28F) list no mechanism and say so. The tab is still fixed to cardiovascular disease; a disease selector is the natural next step and nobody has scoped it.

## What the follow-up sessions added

**G10. Atlas facts in the patient knowledge base.** The nine `atlas_*.metta` files in the repository root are loaded into the same space as the patient rules since the 17 December merge (`a083516`). Metformin gains a second route to coronary heart disease through HbA1c, and a patient ranking now lists Metformin twice, for the built-in patients and for a caller's own. Diagnosis, supplements, risk and LinAge2 answers are unchanged. This is on the deployed server. Decide one of two: load the Atlas files only for Atlas requests, as before the merge, which restores the recorded answers with no re-recording (the triage's recommendation); or accept Atlas routes in the patient graph, return one entry per compound, and re-record the goldens.

**G11. The retired `RCT_Human` tier. Done, the other way round.** The triage recommended restoring the equation `13c046c` removed. That is wrong: Igor removed it on purpose, and `test_no_production_tier_claims_certainty` holds that no tier has confidence 1.0. The equation stays out. What was stale is fixed: the translator's first few-shot example and the smoke test in `pln_chat/API.md` now ask for `SingleHumanTrial` (0.7), and the ontology test accepts a declared category with no confidence. Still open, for Igor: the tier remains declared, so the paper expander offers it first, and a caller fact that names it keeps its confidence unevaluated. The server's custom ontology files were not searched for it.

**G12. Repair the stale and environment-bound tests. Done.** Groups D, E and F of the triage. Two things to know. The runner loads the whole application knowledge base whatever files a caller names, so the tests pinned to the curated graph now drop `build/` through a fixture (`curated_kb` in `tests/test_pln_chainer.py`). And the ten setup errors of the chainer tests did not go away: one test passes and nine now fail on the Atlas routes of G10, which is what they fail on without `build/`. The Atlas tab's event is named `on_rank` again. No golden answer was re-recorded.

**G13. One study id, two spellings. Built, switch off.** Atlas links name a study as `PMID:27841876`; the DrugAge build names it `PMID_27841876`, and the pooled animal-lifespan link took no part in the grouping by study at all. The request field `one_paper_one_unit` of `/atlas/rank` corrects it and is off by default; with it off, all 35 recorded rankings are reproduced exactly. Measured in `eval/STUDY_ID_REPORT.md`: one paper in the whole knowledge base is written both ways, and one compound, spermidine, is affected. Under today's rules its score falls from 0.397 to 0.375 and its rank from 70 to 75. At k = 1 nothing moves: spermidine is first there on the animal-lifespan route alone, so the double counting is not why. The switch waits for decision 2, because that paper reports both a mouse experiment and a human cohort. Reported, not changed: the symbol `Colchine` for colchicine (1,192 occurrences in 46 files); the spermidine claim stored twice cites two different papers, which the build does on purpose; six papers are cited by two or more Atlas links with no `EvidenceId` joining them, none on a counted cardiovascular route.

**G14. Engine runs killed at the 60 s deadline.** Three engine runs out of roughly 3,000 were killed at the deadline on queries that take 7 seconds, each time with several engine processes running. The cause is not established. Search the deployed server's log for "exceeded the 60 s deadline" since 17 December before raising any timeout.

**D5-inventory. What could count against a compound. Done.** `eval/HARM_SIDE_INVENTORY.md` reads each of the 68 null or harm results that keep a protective route and says what stored evidence would have pointed the other way. By the kind that fits best: the null trial itself 23, a different population 20, a different endpoint 17, a stored safety finding 3, a dose or formulation mismatch 3, a harm trial 2. So 40 of the 68 are in another context than the route's support, and a null link for those is wrong unless it carries that context (decision 1). Two limits: 16 decisions rest on what the trial is known to be because the record does not state the population (marked in the table; check those before quoting the counts), and the two proposed harm outcomes are barely fed today, since the records hold primary outcomes only and 5 of the 25 relevant ones have posted results.

## The overnight sessions of 19 December

**F4. PeTTaChainer inside the service. Done, opt-in.** `"tv_policy": "pettachainer"` on `/atlas/rank` has every recorded route and every revision valued by PeTTaChainer itself, in its own process beside our engine. It is never a default and the Atlas tab does not offer it; a server without the install answers 503. Install with `bash scripts/setup_pettachainer.sh` (pins in `scripts/pettachainer.pins`). Report: `docs/pettachainer_spike/IN_RUNTIME.md`.
- The Python port (`beta_variance`) matches the chainer to rounding over 2,320 comparisons, including a whole cardiovascular request. The one real difference is 0.0001: the chainer reports a computed confidence of 1 as 0.9999.
- "The system uses Roman's inference" is still not true. Route search, evidence units, the choice between best route and merged conclusion, and the human nulls are ours. Given a compound's routes as one knowledge base, the chainer concludes differently for 78 of the 79 compounds with several routes on a side, mostly by adding up routes that we count once because they share a study.
- It adds about 3 s to a 7 s request. Run on the development Mac only; Linux and Docker are untested, and the deploy changes are proposed in the report, not made.

**B3-ITP. Group sizes of the mouse trials. Done as far as the papers' text goes.** `data/atlas/itp_cohorts.json` and `ITP_COHORTS.md`: 138 of the 164 rows have a size, and two independent readings agree in all 511 filled cells. The 26 empty rows have their sizes in supplement files, which were not read. For decision 2: the 134 control sizes are only 31 control groups, and six recur in two or three papers, so a weight that counts controls once per row counts them several times. One table was read from an image on the publisher's open-access page. Nothing in the ranking uses the sizes.

**B7-sources. What each cited paper supports. Done.** `data/atlas/b7_source_checks.json` and `B7_SOURCE_CHECKS.md`: the 47 observations the review left open concern 57 link-paper pairs. 9 are supported as stored, 41 support a narrower claim, 7 are not supported. The usual finding is a narrower paper: participants who already had the disease (20 pairs), death where the link says occurrence (14), one kind or site of the outcome (14), a composite endpoint (10). The seven not supported: four HbA1c links whose papers measured glucose, a conjugated-estrogens link whose arm was estrogen plus progestin, a torsemide link citing a review with no torsemide trial, and a platelet-aggregation link whose paper says nothing on smoking or aging. 40 of the 57 verdicts rest on the abstract only, and no person has checked the readings. Nothing is applied; the regrades wait for decision 1.

**E1. Candidate links. Done, with a caveat.** `eval/CANDIDATE_LINKS.md` lists 17 compound-disease pairs that are ranked through routes with no direct human trial link, with their routes and their score under each rule set. Lixisenatide and sitagliptin are marked as already tested and null. The ranking by "how far one decisive trial would move the score" mostly reflects how low a pair scores today, as the page says; do not read it as a priority order. No hit rate stands behind any of it.

## Briefs an agent can take now

None are left that need neither a decision nor a person. What an agent could do next, once someone says so:

- **Read the ITP supplements** for the 26 rows without a size (needs permission to fetch supplement files).
- **Apply the B7 regrades** once decision 1 is made; the proposals are in `data/atlas/b7_source_checks.json`.
- **G10**, once Igor and Nikolai choose; the first option is a small change.
- **E2 and E3** once decision 5 is made.
- **Try `pettachainer` on Linux and in the Docker image**, on a machine that has them.
- **A disease selector for the Atlas tab**, which nobody has scoped.

## Decisions for Igor and Nikolai

Unchanged since the cutoff. Record the answer here before changing a default.

| # | Decision | Blocks |
|---|---|---|
| 1 | **Which outcomes and populations can support a claim?** Secondary endpoints, composites, mortality against incidence, proxy exposures, drug classes, combination arms, population and dose. | B1, B7 regrades, F5, D5 comparisons |
| 2 | **What counts as one observation?** Participants, events, independent cohorts or papers; shared controls and overlapping reports; two experiments in one paper. | B1, B3, G13, count-based confidence, ITP weighting |
| 3 | **Which k, and where does reliability enter?** Separate, a single discount on confidence, or an explicit PLN rule. | B1, B4, B5, any default change |
| 4 | **How do strength and transfer work?** Ratios and continuous biomarkers as strength, association against causation, animal results to humans. 58% of stored links carry the floor strength 0.5. | B3, B4, the open question of `LINK_TYPES.md` |
| 5 | **What should be tested next?** A harm outcome and a trial-context comparison that can tell rule sets apart. The inventory (`eval/HARM_SIDE_INVENTORY.md`) proposes bleeding on antiplatelets, hyperkalaemia and kidney failure on aldosterone and renin blockers, and a comparison across trial contexts; together they reach 48 of the 68 null or harm results that keep a route. | D5, E2, E3 |

Two further decisions came out of the follow-up sessions: G10 (do Atlas facts belong in the patient knowledge base) and G3 (is a validation of the relevance layer, not of the ranking, worth two weeks).

The 18 December demo adds one data point for decisions 2 and 3: at k = 1 the PeTTaChainer formulas put spermidine, alfatradiol and sirolimus above every statin for cardiovascular disease, because pooled animal papers outweigh a human trial link.

## Waiting on a person

- **Abdu:** one paragraph of one paper for A7; whether k is set to 1 before paper counts go into PeTTaChainer; F5 after B1.
- **Hedra:** the base branch for the ALIS PR (F3; the bridge branch in chatbot-ALIS is uncommitted locally) and the database list (F6; the question is drafted in `EVIDENCE_REVIEW.md`).
- **Michael:** what he meant by the NHANES validation; the question is drafted in `NHANES_VALIDATION_DESIGN.md`.
- **Roman:** the list in `docs/pettachainer_spike/RESULTS.md`, the eight new or sharper questions at the end of `docs/pettachainer_spike/IN_RUNTIME.md` (the pin, shared evidence, one knowledge base per route, k per query), and the two questions in G6.
- **Nil:** confirm the worked rosuvastatin page reached him; it was due before the 18 December call.
- **Igor:** G7, G14, G10 with Nikolai, and the rest of the `RCT_Human` retirement (its declaration, and the server's custom files).
- **Nikolai:** G4, G10 with Igor, and the G3 decisions. JUPITER's per-arm event counts (142 and 251) are recalled, not checked; PubMed Central has no copy of the paper.

## Questions for the next call

Carried over; none was raised on 18 December.

1. Which k for biomedical evidence, and is one observation a participant, an event or a study?
2. What should strength be for an effect size: two event rates, or a probability of doing better such as 1/(1+HR)?
3. How do you state a rule through a continuous biomarker (risk per mmol/L of LDL) in a logic of true/false statements?
4. Does source reliability live inside confidence or in an explicit rule?

## Done, and where it is

| Item | Where |
|---|---|
| A1, A4 | `docs/pln_examples/resveratrol.md`, `docs/pln_examples/genage.md` |
| A2, A3 | `docs/pln_examples/rosuvastatin.md`, `docs/pln_examples/rapamycin.md` |
| A5 | `docs/pettachainer_spike/RESULTS.md` |
| F4 | `docs/pettachainer_spike/IN_RUNTIME.md`, `pln_chat/core/pettachainer_runtime.py`, `scripts/setup_pettachainer.sh` |
| B3-ITP | `data/atlas/itp_cohorts.json`, `docs/atlas_pln/ITP_COHORTS.md` |
| B7-sources | `data/atlas/b7_source_checks.json`, `docs/atlas_pln/B7_SOURCE_CHECKS.md` |
| E1 | `docs/atlas_pln/eval/CANDIDATE_LINKS.md` |
| A6 | `scripts/atlas/examples/` |
| B2 | `data/atlas/study_records.json`, `docs/atlas_pln/STUDY_RECORDS.md` |
| B6 | `data/atlas/two_sided_rules.json`, `docs/atlas_pln/TWO_SIDED_RULES.md`, `docs/atlas_pln/eval/TWO_SIDED_REPORT.md` |
| C1–C3 | `pln_chat/core/tv_policy.py`, `pln_chat/core/atlas_tv.py`, `docs/atlas_pln/eval/TV_POLICY_REPORT.md` |
| D1 | `data/atlas/trial_outcomes.json`, `docs/atlas_pln/eval/TRIAL_OUTCOMES.md` |
| D2–D4 | `scripts/atlas/eval/backtest.py`, `docs/atlas_pln/eval/BACKTEST_REPORT.md` |
| F1, G1, G9 | `pln_chat/atlas_tab.py` |
| G2 | `docs/atlas_pln/eval/TRACE_COMPARISON.md`, `scripts/atlas/eval/trace_comparison.py` |
| G3 (design) | `docs/atlas_pln/NHANES_VALIDATION_DESIGN.md` |
| G5 | `docs/atlas_pln/LINK_TYPES.md`, `scripts/atlas/link_types.py` |
| G8 | `docs/atlas_pln/SUITE_TRIAGE_2026-12-18.md` |
| D5-inventory | `docs/atlas_pln/eval/HARM_SIDE_INVENTORY.md`, `data/atlas/harm_side_decisions.json` |
| G13 | `pln_chat/core/study_ids.py`, `docs/atlas_pln/eval/STUDY_ID_REPORT.md` |
| G11 | `pln_chat/prompts/few_shot_examples.json`, `pln_chat/API.md`, `tests/test_ontology_expansion.py` |
| G12 | `tests/` (`test_linage2.py`, `test_atlas_safety.py`, `test_pln_chainer.py`, `test_pln_fixes.py`, `test_patient_stack.py`, `test_petta_sandbox.py`, `test_runtime_grounding.py`) |
| F2 | `kb/`, commit `c879295` |

Opt-in work with decisions open (B3, B4, B5, B7) is described in `docs/atlas_pln/EVIDENCE_REVIEW.md`.

## Sources

- The 11 December list and its 18 December cutoff status; `docs/atlas_pln/HANDOFF_2026-12-18.md`.
- The 18 December call transcript (computer generated).
- The first full-suite run with the engine, 18 December, and its triage.
- The reports of the four follow-up sessions of 18 December (G2, G3, G5, G8).
