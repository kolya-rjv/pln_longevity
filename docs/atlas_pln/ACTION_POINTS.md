# PLN confidence: unified action points

**As of 18 December 2026, evening, after the call and the four follow-up sessions.** This list is the 11 December list plus what the 18 December call added (the Fibonacci step: list N + call N+1). It replaces `HANDOFF_2026-12-18.md` as the place to look for what is open.

- **From the 11 December list (31 items):** 17 complete, 4 implemented with decisions open, 10 open.
- **From the 18 December call and its follow-up sessions (14 items, G1–G14):** 4 complete (G1, G2, G5, G8), 1 with its design done and a decision open (G3), 9 open.
- **Next call:** not scheduled; the group is off for two weeks, so probably 8 January 2027.

The four technical questions prepared for the PLN team were not raised on 18 December, so the five joint decisions are all still open.

## Running an agent on an item

Each open item below that an agent can take has a brief: goal, where to start, what done looks like, and which files it touches. Common ground for every brief:

- **Start from `origin/main`**, on a branch `action-points/<id>-<slug>`. Commit there. Do not push and do not merge.
- **Engine.** `/atlas/rank` and the engine tests need two git-ignored directories: `.petta/PeTTa` (`bash scripts/setup_petta.sh`) and `build/` (`PYTHON=.venv/bin/python bash scripts/run_etl.sh`). In a worktree, symlink both from the main checkout instead of rebuilding.
- **Tests.** Run only the test files the change touches. The full suite takes 3.5 hours with the engine, about 2.6 of them in one test of `tests/test_pln_fixes.py`, and has 57 known failures on `main`, each explained in `SUITE_TRIAGE_2026-12-18.md`. Never run it in the foreground.
- **Numbers.** Every figure in a page or report comes from code or a recorded response, not typed by hand. `scripts/atlas/examples/` shows the pattern (`--check` regenerates byte for byte).
- **No default changes.** New scoring stays opt-in until the decision it depends on is recorded here.
- **No paid API calls** and no message sent to a person. Draft the message and stop.

Items that touch the same files must not run at the same time. The "Touches" line of each brief says which.

## Status at a glance

| ID | Item | From | Status | Waiting on |
|---|---|---|---|---|
| A1–A6 | Worked examples, chainer comparison, generator | 11 Dec | Done | |
| A7 | Ontology-then-parsing example | 11 Dec | Open | Abdu |
| B1 | Agree the study record | 11 Dec | Open | Decisions 1–4 |
| B2 | Study sizes for the human links | 11 Dec | Done | |
| B3 | Signed DrugAge pooling | 11 Dec | Opt-in, open | ITP counts (agent), decisions 2–4 |
| B4 | Common database valuation | 11 Dec | Opt-in, open | Decisions 3–4 |
| B5 | Configurable reliability | 11 Dec | Opt-in, open | Decision 3 |
| B6 | Two-arm trials as two-sided rules | 11 Dec | Done | |
| B7 | Evidence attribution corrections | 11 Dec | Applied, open | Decision 1, source checks (agent) |
| C1–C3 | Truth-value policy layer and report | 11 Dec | Done | |
| D1–D4 | Trial outcomes and backtest | 11 Dec | Done | |
| D5 | Decide what the backtest result changes | 11 Dec | Open | Decision 5; inventory (agent) |
| E1–E3 | Hypothesis generation | 11 Dec | Open | D5 for hit rates; E1 can start |
| F1 | Show the atlas at the call | 11 Dec | Done 18 Dec | |
| F2 | KB layout and Atlas integration | 11 Dec | Done | |
| F3 | ALIS draft PR | 11 Dec | Open | Hedra |
| F4 | PeTTaChainer in our PeTTa runtime | 11 Dec | Open | Agent; Roman for the pin |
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
| G9 | Atlas tab: explain the PC groups | 18 Dec | Open, optional | Agent |
| G10 | Atlas facts in the patient knowledge base | Triage | Open | Igor and Nikolai, then agent |
| G11 | Restore the confidence of `RCT_Human` | Triage | Open | Agent |
| G12 | Repair the stale and environment-bound tests | Triage | Open | Agent |
| G13 | One study id, two spellings | G2, G5 | Open | Agent |
| G14 | Engine runs killed at the 60 s deadline | Triage | Open | Igor (server log) |

## What the 18 December call added

The demo showed the Atlas tab with the rule-set picker. Nil, Jonathan and Michael all asked to see the reasoning itself. Michael, who knows the domain, said the cardiovascular list looks right (statins, calcium channel blockers, beta blockers). Roman and Hedra were absent.

**G1. PLN statements and trace in the Atlas tab. Done.** Each compound's block now shows its stored `Effect` links, the `Implication` the chainer reasons on, every route with its truth value, both conclusions with the score, and the chainer's trace. The tables and blocks follow the picked rule set, with today's rank beside each. Commits `cf19c70`, `3669a2c`, `9644be4`. Found on the way: `tv_two_sided` matched no link on a real ranking, fixed in `81b5ba0`.

**G2. Compare traces across rule sets and sexes. Done.** The answer to Michael's question is that the stable top is not robustness. Over the 35 cardiovascular cases, all 350 top-10 places are read from one direct compound-to-disease link, and a one-link route has the same truth value under every rule set. Multi-link routes are counted and never outweigh the direct link of the same item. The rule sets do reorder the investigational list, where few items have a direct link. Report: `eval/TRACE_COMPARISON.md`.

**G3. Validate on held-out NHANES patients. Design done.** The verdict is that NHANES death records can test the table that maps PC groups to causes of death, and the clock on 2003–2004 participants it was not fitted to. They cannot test the intervention ranking: drug use against mortality is confounded by indication. The estimate is 10 to 12 working days, and no NHANES microdata is on this machine. Section 9 of `NHANES_VALIDATION_DESIGN.md` lists five decisions, and a question to Michael about what he meant is drafted there, not sent.

**G4. Clarifications to the PLN team.** Five things need a follow-up note, with the Atlas tab link once G7 is done:

1. Harmful is not the complement of protective. They are two conclusions from routes of opposite sign, each with its own truth value.
2. Double counting is guarded against by design: every link names its study, and routes that share a study are not merged. DrugAge holds animal lifespan experiments only, so no human trial is in it. The guard has a gap (G13): a paper cited by both an Atlas link and a DrugAge row is not recognised as one study. Say so, or fix G13 first.
3. DrugAge-heavy compounds rise at k = 1 because many papers pool, not because strains or doses count separately. Rows of one paper count once.
4. The engine is PeTTa with the lib_pln-based chainer. Roman's rules are his formulas ported to Python and applied to the same routes. PeTTaChainer itself was run on four cases only (`docs/pettachainer_spike/RESULTS.md`).
5. "The ranking barely changes" is not evidence that the rule sets agree (G2). For approved drugs they are never asked to disagree, because one direct link decides each score.

People to tag: Nil Geisweiller, Jonathan Warrell, Michael Duncan, Matthew Ikle, Roman Treutlein, Kennedy Schaal, Igor Yi.

**G5. Note on our link types. Done.** `LINK_TYPES.md` is generated from the knowledge base and one recorded request. The Atlas files store 1,376 `Effect` links in seven from-to kinds; an eighth, compound to animal lifespan, is built from DrugAge rows at request time. 803 of the 1,376 (58%) carry the floor strength 0.5, which bears on decision 4. Inside a derivation only modus ponens and not-elimination fire; revision is applied afterwards. The recorded request has no route through a mechanism. The library's formulas were not compared with the PLN book.

**G6. Questions for Roman.** Two from Jonathan on the call, added to the list in `docs/pettachainer_spike/RESULTS.md`: is the chainer's result the same on every run of the same atomspace, and is revision independent of the order in which routes are merged? Nil expects yes to convergence and was not sure about either.

**G7. Redeploy `main`.** The server shown on the call predates the trace work. After pulling, restart it. `markdown-it-py` renders the trace; it is pinned in `deploy/constraints.txt` and arrives with Gradio, but `pln_chat/requirements.txt` does not name it. Add the line.

**G8. Triage the 57 failing tests. Done.** `SUITE_TRIAGE_2026-12-18.md` explains all 47 failures and 10 errors. Twelve failures are two real changes in what `main` answers (G10, G11). The other 35 failures and the 10 errors are tests that are stale or assume `build/` is absent (G12), and one run that could not be reproduced (G14). The earlier breakage of `tests/test_api.py` is gone.

**G9. Atlas tab: explain the PC groups. Optional.** Nobody asked for this. The dropdown shows raw `PC1M` with no meaning attached, and the tab is fixed to cardiovascular disease. Brief below.

## What the follow-up sessions added

**G10. Atlas facts in the patient knowledge base.** The nine `atlas_*.metta` files in the repository root are loaded into the same space as the patient rules since the 17 December merge (`a083516`). Metformin gains a second route to coronary heart disease through HbA1c, and a patient ranking now lists Metformin twice, for the built-in patients and for a caller's own. Diagnosis, supplements, risk and LinAge2 answers are unchanged. This is on the deployed server. Decide one of two: load the Atlas files only for Atlas requests, as before the merge, which restores the recorded answers with no re-recording (the triage's recommendation); or accept Atlas routes in the patient graph, return one entry per compound, and re-record the goldens.

**G11. Restore the confidence of `RCT_Human`.** Commit `13c046c` (B7) replaced `(= (evidence-confidence RCT_Human) 1.0)` with a comment and left the tier declared. The query returns nothing, yet the first few-shot example and the deployment smoke test in `pln_chat/API.md` ask it. Brief below.

**G12. Repair the stale and environment-bound tests.** 34 failures and 10 errors show no wrong answer. Brief below.

**G13. One study id, two spellings.** Atlas links name a study as `PMID:27841876`; the DrugAge build names it `PMID_27841876`. Spermidine's human cohort link and its animal-lifespan route cite that one paper, and the ranker merges them as independent evidence. The paper reports both a mouse experiment and a human cohort, so whether they are one observation or two is decision 2; today the code does not get to ask. Brief below. Also noticed: the symbol for colchicine is spelled `Colchine`; one spermidine claim is stored twice with two citations; amlodipine and colchicine tie exactly, so their order is decided by name.

**G14. Engine runs killed at the 60 s deadline.** Three engine runs out of roughly 3,000 were killed at the deadline on queries that take 7 seconds, each time with several engine processes running. The cause is not established. Search the deployed server's log for "exceeded the 60 s deadline" since 17 December before raising any timeout.

## Briefs an agent can take now

These need no decision and no person. G11, G13, B3-ITP and D5-inventory touch different files and can run in parallel. G12 edits tests only. G9 is the only one that edits `pln_chat/atlas_tab.py`. Take G11 and G12 first: they concern the deployed server and the test suite everything else relies on.

### G11 · Restore the confidence of `RCT_Human`

- **Goal:** `!(evidence-confidence RCT_Human)` answers 1.0 again.
- **Start from:** `SUITE_TRIAGE_2026-12-18.md` group B, `kb/rules/epistemic_calibration.metta` (lines 10 and 30), `pln_chat/prompts/few_shot_examples.json`, `pln_chat/API.md` line 74.
- **Do:** restore the one equation. Do not retire the tier in this change; that touches the declaration, the few-shot example, `API.md`, `evidence-tier`, the ranker and the explanation wording together, and is a separate decision.
- **Done when:** `tests/test_ontology_expansion.py::test_the_evidence_category_enum_is_read_from_the_calibration_authority` passes and the smoke query answers 1.0 through `run_query`.
- **Touches:** `kb/rules/epistemic_calibration.metta`.
- **Size:** an hour.

### G12 · Repair the stale and environment-bound tests

- **Goal:** the tests that fail without a wrong answer pass, with `build/` present and without it.
- **Start from:** `SUITE_TRIAGE_2026-12-18.md` groups D, E and F.
- **Do:** group D, one line: the helper at `tests/test_linage2.py:364` keeps a path when it is in the root or under `kb/` (28 tests). Group E: `tests/test_atlas_safety.py:666` looks the Atlas tab's click event up by its current name, `_on_run`, and sends the seven inputs the button has (1 test). Group F: make the five failures and ten setup errors hold with `build/` present, by fixing the assumption, not by loosening a bound until it passes; say for each what you changed and why.
- **Done when:** the affected files pass in both layouts, and no golden answer was re-recorded. The group A goldens stay failing until G10 is decided.
- **Touches:** `tests/` only. Do not run with G10 in flight.
- **Size:** 1 day.

### G13 · One study id, two spellings

- **Goal:** a paper is one study to the ranker however its id was written.
- **Start from:** `eval/TRACE_COMPARISON.md` (the spermidine worked item), `build/drugage_etl.metta` (`ReportedIn … PMID_<id>`), `pln_chat/core/atlas_ranker.py` (evidence units), `pln_chat/core/atlas_tv.py` (`TwoSidedTable.get`, which already strips `PMID:`).
- **Do:** find every place a study id is compared and make one normalising function serve them all. List every compound whose routes share a paper across the two spellings, with its score before and after. Fix the `Colchine` symbol and the duplicated spermidine claim only if nothing else reads them; otherwise report them.
- **Done when:** a test shows the two spellings name one evidence unit, and a short report lists the compounds whose score moves. The change stays behind a flag until decision 2 says whether a mouse experiment and a human cohort in one paper are one observation.
- **Touches:** `pln_chat/core/atlas_ranker.py`, `pln_chat/core/atlas_tv.py`, a test file. Do not run with F4.
- **Size:** 1 day.

### B3-ITP · Verify the ITP cohort counts

- **Goal:** fill the group sizes of the Interventions Testing Program rows from the original papers, so they can be used as weights.
- **Start from:** `python scripts/atlas/itp_cohorts.py > build/itp_cohorts.csv` (164 rows, 15 papers), `docs/atlas_pln/EVIDENCE_REVIEW.md` section B3.
- **Do:** for each paper, read the methods and tables through PubMed and PubMed Central and record treated and control group sizes per sex and site, with the quoted sentence or table. Have a second, independent read of each paper, as B2 did. Leave a cell empty when the paper does not state it.
- **Done when:** a committed `data/atlas/itp_cohorts.json` holds the counts with quotes, the two reads' agreement is reported, and nothing in the ranking has changed.
- **Touches:** `data/atlas/`, `scripts/atlas/itp_cohorts.py`, `docs/atlas_pln/EVIDENCE_REVIEW.md`.
- **Size:** 2–3 days.

### B7-sources · Remaining source checks

- **Goal:** close the full-text and study-design questions the B7 review left open.
- **Start from:** `docs/atlas_pln/EVIDENCE_REVIEW.md` section B7, `data/atlas/study_records.json`.
- **Do:** for each flagged link, read the cited paper and record whether the endpoint, population and arm support the link as stored. Propose a regrade; do not apply it.
- **Done when:** a table of flagged links with verdict and quote is added to the evidence review. Applying any regrade waits for decision 1.
- **Touches:** `docs/atlas_pln/EVIDENCE_REVIEW.md` only. Do not run at the same time as B3-ITP.
- **Size:** 2 days.

### D5-inventory · What could point against a compound

- **Goal:** prepare decision 5 by listing the harm-side evidence we could add, since the backtest cannot work while every route is protective.
- **Start from:** `docs/atlas_pln/eval/TRIAL_OUTCOMES.md`, `data/atlas/trial_outcomes.json` (129 null and 2 harm results), `atlas_safety_facts.metta`, `data/atlas/safety.json`.
- **Do:** for the 68 null or harm results that keep a route, say what kind of stored evidence would have pointed the other way: a null trial as evidence, a harm trial, a safety finding, a population or dose mismatch. Count how many of the 68 each kind would reach. Propose two candidate harm outcomes and one trial-context comparison.
- **Done when:** `docs/atlas_pln/eval/HARM_SIDE_INVENTORY.md` is generated from the data, with the counts per kind.
- **Touches:** `docs/atlas_pln/eval/`, a script under `scripts/atlas/eval/`.
- **Size:** 2 days.

### F4 · PeTTaChainer inside our PeTTa runtime

- **Goal:** run PeTTaChainer on our routes inside the service, so Roman's rules are his code and not our port.
- **Start from:** `docs/pettachainer_spike/RESULTS.md`, branch `pettachainer-spike`, `pln_chat/core/metta_runtime.py`, `scripts/setup_petta.sh`.
- **Do:** pin PeTTaChainer at a commit and the PeTTa it needs (the spike needed Roman's fork, branch `pr/compact-datatypes`, upstream pull request 293). Run the four spike cases and the rosuvastatin and rapamycin routes through it from the service, and compare with the Python port to six decimals.
- **Done when:** a `tv_policy` value runs the real chainer behind a flag, the comparison is in a report, and the default is unchanged. If our pinned PeTTa and the one PeTTaChainer needs cannot coexist, say so and stop.
- **Touches:** `pln_chat/core/`, `scripts/setup_petta.sh`, `deploy/`. Do not run with G10 or G13 in flight.
- **Size:** 2–3 days. The pin is a question for Roman (G6); the spike can start without the answer.

### E1 · Candidate links without direct human evidence

- **Goal:** list compound-disease pairs that have route support and no direct trial link, under each rule set.
- **Start from:** `scripts/atlas/eval/backtest.py`, `pln_chat/core/atlas_tv.py`, `docs/atlas_pln/eval/BACKTEST_REPORT.md`.
- **Do:** over the cardiovascular areas, collect the pairs, their routes and their score under each rule set. Rank them by how far a decisive study would move the score. State at the top that no hit rate stands behind the ranking, because the backtest did not separate the rule sets.
- **Done when:** `docs/atlas_pln/eval/CANDIDATE_LINKS.md` is generated. E2 (a card per candidate) and E3 (route patterns as learned rules) wait for D5.
- **Touches:** `docs/atlas_pln/eval/`, a script under `scripts/atlas/eval/`.
- **Size:** 2 days.

### G9 · Atlas tab: explain the PC groups

- **Goal:** make the PC-group dropdown readable to someone who does not know LinAge2.
- **Start from:** `pln_chat/atlas_tab.py` (`pc_choices`), `atlas_linage2_pc.metta`, `tests/test_atlas_explain.py`.
- **Do:** label each group with the mechanisms its rows list. After a ranking, list the mechanisms and biomarkers the chosen groups made relevant. A disease selector and taking the groups from a patient in the My Patient tab are larger; propose them, do not build them.
- **Done when:** the labels and the relevance list render on a real ranking and the tab tests pass.
- **Touches:** `pln_chat/atlas_tab.py`, `tests/test_atlas_explain.py`. The only brief that edits the tab.
- **Size:** half a day.

## Decisions for Igor and Nikolai

Unchanged since the cutoff. Record the answer here before changing a default.

| # | Decision | Blocks |
|---|---|---|
| 1 | **Which outcomes and populations can support a claim?** Secondary endpoints, composites, mortality against incidence, proxy exposures, drug classes, combination arms, population and dose. | B1, B7 regrades, F5, D5 comparisons |
| 2 | **What counts as one observation?** Participants, events, independent cohorts or papers; shared controls and overlapping reports; two experiments in one paper. | B1, B3, G13, count-based confidence, ITP weighting |
| 3 | **Which k, and where does reliability enter?** Separate, a single discount on confidence, or an explicit PLN rule. | B1, B4, B5, any default change |
| 4 | **How do strength and transfer work?** Ratios and continuous biomarkers as strength, association against causation, animal results to humans. 58% of stored links carry the floor strength 0.5. | B3, B4, the open question of `LINK_TYPES.md` |
| 5 | **What should be tested next?** A harm outcome and a trial-context comparison that can tell rule sets apart. | D5, E2, E3 |

Two further decisions came out of the follow-up sessions: G10 (do Atlas facts belong in the patient knowledge base) and G3 (is a validation of the relevance layer, not of the ranking, worth two weeks).

The 18 December demo adds one data point for decisions 2 and 3: at k = 1 the PeTTaChainer formulas put spermidine, alfatradiol and sirolimus above every statin for cardiovascular disease, because pooled animal papers outweigh a human trial link.

## Waiting on a person

- **Abdu:** one paragraph of one paper for A7; whether k is set to 1 before paper counts go into PeTTaChainer; F5 after B1.
- **Hedra:** the base branch for the ALIS PR (F3; the bridge branch in chatbot-ALIS is uncommitted locally) and the database list (F6; the question is drafted in `EVIDENCE_REVIEW.md`).
- **Michael:** what he meant by the NHANES validation; the question is drafted in `NHANES_VALIDATION_DESIGN.md`.
- **Roman:** the list in `docs/pettachainer_spike/RESULTS.md`, plus the two questions in G6.
- **Nil:** confirm the worked rosuvastatin page reached him; it was due before the 18 December call.
- **Igor:** G7, G14, and G10 with Nikolai.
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
| A6 | `scripts/atlas/examples/` |
| B2 | `data/atlas/study_records.json`, `docs/atlas_pln/STUDY_RECORDS.md` |
| B6 | `data/atlas/two_sided_rules.json`, `docs/atlas_pln/TWO_SIDED_RULES.md`, `docs/atlas_pln/eval/TWO_SIDED_REPORT.md` |
| C1–C3 | `pln_chat/core/tv_policy.py`, `pln_chat/core/atlas_tv.py`, `docs/atlas_pln/eval/TV_POLICY_REPORT.md` |
| D1 | `data/atlas/trial_outcomes.json`, `docs/atlas_pln/eval/TRIAL_OUTCOMES.md` |
| D2–D4 | `scripts/atlas/eval/backtest.py`, `docs/atlas_pln/eval/BACKTEST_REPORT.md` |
| F1, G1 | `pln_chat/atlas_tab.py` |
| G2 | `docs/atlas_pln/eval/TRACE_COMPARISON.md`, `scripts/atlas/eval/trace_comparison.py` |
| G3 (design) | `docs/atlas_pln/NHANES_VALIDATION_DESIGN.md` |
| G5 | `docs/atlas_pln/LINK_TYPES.md`, `scripts/atlas/link_types.py` |
| G8 | `docs/atlas_pln/SUITE_TRIAGE_2026-12-18.md` |
| F2 | `kb/`, commit `c879295` |

Opt-in work with decisions open (B3, B4, B5, B7) is described in `docs/atlas_pln/EVIDENCE_REVIEW.md`.

## Sources

- The 11 December list and its 18 December cutoff status; `docs/atlas_pln/HANDOFF_2026-12-18.md`.
- The 18 December call transcript (computer generated).
- The first full-suite run with the engine, 18 December, and its triage.
- The reports of the four follow-up sessions of 18 December (G2, G3, G5, G8).
