# Four truth-value cases run in the real PeTTaChainer

Run on 11 Dec 2026 for item A5 of the action points from that day's call.
Until now we had only re-implemented PeTTaChainer's published formulas in
Python. Here the chainer itself was installed and given four small cases.

## Result

PeTTaChainer installed, passed its own MeTTa test suite (164 of 164 files),
and ran all four cases at k = 800 and k = 1. In all eight runs it returned the figures
our re-implementation had given. A plain-Python recomputation kept in this
folder (`reference_formulas.py`) matches its output exactly.

So the formulas were read correctly. The agreement depends on the assumptions
listed below, and two of the checks show where the chainer does more than
those formulas:

- A one-sided rule gives a different answer once other stored facts let the
  chainer estimate base rates (check D).
- A direct rule and a two-link route from the same premise are not revised
  together. The direct rule takes precedence and the route barely counts
  (check H). This bears on the rosuvastatin example (A2), where a trial link
  sits next to a biomarker route.

Terms used below. A truth value is (strength, confidence). `k` is the number
of observations that gives confidence 0.5, so a confidence c stands for
n = c k / (1 - c) observations. For a rule "A implies B", the "with" side is
P(B given A) and the "without" side is P(B given not A). A one-sided rule
states only the "with" side.

## The four cases

"Our figure" is the one in the task brief, from our re-implementation.
PeTTaChainer's output is rounded to six decimals here; the full output is in
`output/k800.txt` and `output/k1.txt`.

| Case | Inputs | k | Our figure | PeTTaChainer | Note |
|---|---|---|---|---|---|
| 1. Two-link route, one-sided rules | Certain premise; rule 1 (0.5, 0.70); rule 2 (0.5, 0.75) | 800 | (0.50, 0.0135) | (0.5, 0.013537) | Same |
| | | 1 | (0.50, 0.8104) | (0.5, 0.810417) | Same |
| 2. Same route, "without" side stated | As case 1, plus (0.02, 1.0) as the "without" side of both rules | 800 | (0.26, 0.8087) | (0.26, 0.808669) | Same |
| | | 1 | (0.26, 0.8046) | (0.26, 0.804613) | Same |
| 3. Two-arm trial as one rule | Certain premise; "with" 142/8901, "without" 251/8901, each at confidence 8901/(8901 + k) | 800 | about (0.016, 0.9175) | (0.015953, 0.917534) | Same |
| | | 1 | (0.016, 0.9999), not in the brief, same formula | (0.015953, 0.999888) | Same |
| 4. Revision of two facts | (0.0, 0.90) and (0.1304, 0.90) for one statement | 800 | (0.0652, 0.9474) | (0.0652, 0.947368) | Same |
| | | 1 | (0.0652, 0.9474) | (0.0652, 0.947368) | Same, at any k |

There was no difference to explain. What follows says why each case comes out
as it does, with the place in PeTTaChainer's code or documents. File and line
references are to PeTTaChainer at commit `33cca34`; `truth_values.metta` is
`third_party/pln_formulas/metta/truth_values.metta` and `LANGUAGE_SPEC.md` is
`pettachainer/LANGUAGE_SPEC.md`.

**Case 1.** The chainer turns a one-sided rule into a two-sided one before
using it. It reads the base rates of both sides from stored facts and infers
the "without" side from them. When it cannot, that side is unknown: strength
0.5 with no evidence (`LANGUAGE_SPEC.md` lines 847 to 861, `truth_values.metta`
lines 444 to 461). Here it cannot, for two reasons that each suffice: the
premise's only stored fact puts its base rate at 1, and the conclusions have
no stored facts at all.

The first step uses the "with" side only, because the premise is certain, and
returns (0.5, 0.70). In the second step half the weight falls on the unknown
side, which carries the variance of a uniform prior, 1/12 (`truth_values.metta`
lines 74 to 78). That variance is what takes the confidence down to 0.0135 at
k = 800. At k = 1 the same variance is worth two observations, which is
already confidence 0.67, so the route ends at 0.81, above both of its links.

The strength 0.50 says nothing about our links in this case. Both links are
0.5 and the unknown side is centred on 0.5, so any mix of them is 0.5.

**Case 2.** A rule stated with both sides is used as written
(`truth_values.metta` lines 448 and 449). No base rate is read and no prior is
applied. The strength is 0.5 × 0.5 + 0.5 × 0.02 = 0.26.

**Case 3.** With a certain premise the answer is the "with" side unchanged:
the treated arm's event rate at that arm's confidence. The "without" side
plays no part. The same rule with the premise certainly false returns the
placebo arm, (0.028199, 0.917534) at k = 800. The chainer answers "how likely
is the event", not "how much does the drug change it".

**Case 4.** Two facts stored under different proof names are revised by
adding their observation counts (`merge-stv-fields`, `truth_values.metta` lines
679 to 694). Each 0.90 stands for 9k observations, the sum is 18k, and
18k/(18k + k) = 18/19 whatever k is. The proof is
`(merge/revision paper2 paper1)`. This is the figure lib_pln gives.

**Priors that did not come into play.** `bayes-shrink` (`truth_values.metta`
lines 58 to 65) pulls an estimate toward a centre with a weight of at most
0.2 observations by default. It is applied where a "without" side is inferred
from base rates (line 457) and where a rule is read backwards (lines 538 to
544). None of the four cases does either. Check D does the first.

## What we had to assume

1. **k.** Both values were run. k is one setting for the whole process and
   must be set before any knowledge is added.
2. **The premise is certain**, `(STV 1.0 1.0)`. A premise of strength 1.0 at
   confidence 0.9 gives the same answer to seven decimals (check E).
3. **A stored link is a rule, and its strength is a conditional
   probability.** Our `(Effect X Y Neg (stv 0.5 0.7))` became
   `(Implication X Y)` with P(Y given X) = 0.5. Our strengths are not
   conditional probabilities. Both 0.5s are the floor of our hazard-ratio
   rule: a placeholder that records a direction and no size (header of
   `atlas_biomarkers_cvd.metta`). The chainer takes them as probabilities all
   the same.
4. **Our confidence is a count of observations.** At k = 800 a stored 0.70 is
   read as 1,867 observations and 0.90 as 7,200. At k = 1 they are 2.3 and 9.
5. **Direction is folded into the statement names** (`LdlLowered`,
   `ChdRiskLowered`). The chainer has no "Neg" or "Pos".
6. **Statements are propositions about no one in particular.** Writing the
   rules over an individual, with one person stored, gives the same answer
   (check A).
7. **Case 2: the "without" side is 0.02, held as certain.** We chose that
   number. No source gives it.
8. **Case 3: one observation is one participant.** The per-arm counts (142
   and 251 of 8,901) are recalled from the JUPITER paper and agree with the
   rates in its abstract; check them against the full text before quoting.
9. **Case 4: the two papers are independent**, so each fact has its own proof
   name. One name with two different values is rejected.
10. **Search budget.** Queries ran with 100 steps. Two steps and 5,000 steps
    give the same answer (check G).

## Checks on those assumptions

Each check changes one thing and asks again
(`cases/checks_assumptions.metta`). The formulas script reproduces every
figure in this table too, which is how the explanations in the last column
were confirmed.

| Check | What changes | k = 800 | k = 1 | What it shows |
|---|---|---|---|---|
| A | Case 1 with rules over an individual, one person stored | (0.5, 0.013537) | (0.5, 0.810417) | Same as case 1 |
| B | Case 1 with no premise, asking for "rosuvastatin implies lower CHD risk" as a rule | (0.5, 0.013537) | (0.5, 0.810417) | Same as case 1 |
| C | Case 1 with both conclusions declared complete (`set-complete-predicate`) | (0.25, 0.009864) | (0.25, 0.647222) | The unknown "without" side is centred on 0 in place of 0.5, so the strength is the product of the links, as in our own chainer |
| D | Check A plus four other people with stored facts, a made-up population | (0.361198, 0.011895) | (0.410714, 0.668223) | The "without" side of the second rule is now inferred from base rates, so the answer moves |
| E | Case 1 with the premise at (1.0, 0.9) | (0.5, 0.013537) | (0.5, 0.810417) | Same as case 1 to seven decimals |
| F | Two two-sided rules from two different certain premises to one conclusion | (0.5, 0.842105) | (0.5, 0.842105) | Two derived values revise by adding counts, as the stored facts of case 4 do |
| G | Case 1 at 2 and at 5,000 search steps | (0.5, 0.013537) | (0.5, 0.810417) | The budget does not matter here |
| H | Case 2 plus a direct rule from the same premise, (0.8, 0.85) with and (0.02, 1.0) without, values made up | (0.799976, 0.85) | (0.8, 0.85) | The direct rule wins; the route is not revised with it |

**Check D in detail.** The four other people give P(LDL lowered) = 1/4 and
P(CHD risk lowered) = 1/4. With P(B given A) = 0.5, the chainer infers
P(B given not A) = (1/4 - 1/4 × 0.5) / (1 - 1/4) = 1/6, at a quarter of the
least of the three confidences. It then reads that estimate under a prior
centred on 0.5 (`bayes-shrink`), which gives 0.222 at k = 800 and 0.321 at
k = 1. So for a one-sided rule the answer depends on what else the knowledge
base stores about the same statements. Rates can be pinned with
`set-base-rate`.

**Check F in detail.** Revision is the default way two rule-derived values of
one statement are combined. PeTTaChainer's `docs/metta/combination_modes.md`
says the chainer switches to an odds or noisy-OR combination for a conclusion
once stored outcomes of that conclusion clearly favour one. We did not
exercise that.

**Check H in detail.** The proof reads
`(specializes (by direct premise) (by ldlChd (by statinLdl premise)) ...)`.
The chainer ranks estimates of one statement by how specific their conditions
are before it combines anything. The direct rule reads the premise itself;
the route reads a statement derived from that premise, which the chainer
treats as the more general condition. The general estimate, here the route's
(0.26, 0.81), then serves only as the prior under which the specific one is
read, with a weight of at most 0.2 observations
(PeTTaChainer's `docs/metta/prior_definition.md`, and its penguin example in
`tests/metta/test_default_exception.metta`). Revising the two by counts would
have given about (0.57, 0.91) at k = 800.

## Versions

| | Commit | Date | Where from |
|---|---|---|---|
| PeTTaChainer | `33cca3436747b94402a7f83f245c3aec43322ddf` | 16 Nov 2026 | `github.com/rTreutlein/PeTTaChainer`, `master`; still the head on 11 Dec 2026 |
| PeTTa | `3681b9baa28d005dfbad21ad9b5d46b243b1e323` | 28 Oct 2026 | `github.com/rTreutlein/PeTTa`, branch `pr/compact-datatypes` |

SWI-Prolog 10.0.2 (Homebrew, arm64 macOS). Python 3.10.22, downloaded by uv.
janus-swi 1.5.2, built from source by uv.

About the PeTTa branch. PeTTaChainer's `pyproject.toml` asks for PeTTa's
`compact-datatypes` branch. `trueagi-io/PeTTa`, where our own
`scripts/setup_petta.sh` clones from, has no such branch. Roman's fork has it
as `pr/compact-datatypes`. That commit is one commit ahead of
`trueagi-io/PeTTa` `main` (`ee5cacb`, 28 Oct 2026) and is the head of pull
request 293 there, which was not merged as of 11 Dec 2026. Our own pinned
PeTTa (`fea8317`, 15 Oct 2026) is an ancestor of it, 25 commits behind.

## Install steps that worked

Everything went into `.petta/pettachainer_spike/`, which `.gitignore` already
covers (`.petta/`). The install worked at the first attempt.

```sh
mkdir -p .petta/pettachainer_spike/repos && cd .petta/pettachainer_spike
git clone https://github.com/rTreutlein/PeTTaChainer repos/PeTTaChainer
git clone https://github.com/rTreutlein/PeTTa PeTTa
git -C PeTTa checkout --detach origin/pr/compact-datatypes
python3 -m venv bootstrap && bootstrap/bin/pip install uv
cd repos/PeTTaChainer
PATH=/opt/homebrew/bin:$PATH ../../bootstrap/bin/uv sync --frozen
.venv/bin/petta tests/metta/test_var_head.metta -s
PETTA_JOBS=4 scripts/test_metta.sh
```

The single regression passes its 8 checks. The suite ends with
`Summary: 164 passed, 0 failed`; the script itself skips one libPLN example.

Things to know:

- **Layout.** `pyproject.toml` points at `../../PeTTa`, so PeTTa must sit two
  levels above the PeTTaChainer checkout. That is why the chainer is under
  `repos/`. Do not put it where `../../PeTTa` would be `.petta/PeTTa`: that
  path is our own pinned PeTTa.
- **uv was not on the machine.** It was installed with pip into a throwaway
  virtual environment inside the scratch folder.
- **`uv sync --frozen` reaches outside the folder.** It downloads CPython
  3.10.22 into `~/.local/share/uv/python`. It also builds janus-swi from
  source, which needs `swipl` on `PATH` and a C compiler.
- **The lock file does not pin PeTTa.** `uv.lock` records the path
  `../../PeTTa` and no commit, so PeTTa is whatever is checked out there.
- **Caches.** `UV_CACHE_DIR` and `PETTA_LOAD_CACHE` were pointed at folders
  inside the scratch folder. By default they are `~/.cache/uv` and
  `~/.cache/petta/loads`.
- **`scripts/test_metta.sh` needs `PETTA_JOBS` on macOS.** Its default is
  `nproc`, which macOS does not have.
- **A harmless error on every run.** Homebrew's SWI-Prolog 10.0.2 ships a
  Janus library linked against a Python 3.9 framework that is not installed,
  and says so at start-up (`janus.so ... Library not loaded`). The suite
  passes regardless. The Python API (`PeTTaChainer().query(...)`) works too,
  through the janus-swi built in the virtual environment; it was tried on
  case 4 only.

## Reproduce

```sh
docs/pettachainer_spike/run_cases.sh .petta/pettachainer_spike/repos/PeTTaChainer
python3 docs/pettachainer_spike/reference_formulas.py
```

The first command runs every file in `cases/` at k = 800 and k = 1, each in
its own process, and rewrites `output/`. It takes a little over two minutes.
The second recomputes the figures from the formulas and fails if any differs
from the chainer's by more than 1e-9.

## Not covered

- PeTTaChainer's Python test suite (`scripts/test_python.py`) and its
  calibration test with recorded known failures were not run.
- Rapamycin (A3) is not encoded. The four cases cover the resveratrol
  revision (A1) and the pieces of the rosuvastatin example (A2).
- Reading a rule backwards (from an observed outcome to its cause) and the
  odds and noisy-OR combination modes were not exercised.
- PeTTaChainer is not vendored and not wired into our runtime. Nothing
  outside this folder changed.

## Questions for Roman

1. **PeTTa commit.** We used `pr/compact-datatypes` at `3681b9b` from your
   fork (pull request 293 upstream, unmerged). Is that the commit
   PeTTaChainer `33cca34` is tested against? `uv.lock` records only the path.
2. **What k = 800 counts.** At 800 our stored confidence of 0.70 reads as
   1,867 observations. Is one observation meant to be a participant, an event
   or a study, and is 800 meant for evidence like ours?
3. **One-sided rules.** Is strength 0.5 with no evidence the intended reading
   of a "without" side nobody stated, so that a two-link route ends at
   confidence 0.0135? For curated links like ours, which do you recommend:
   stating the "without" side, declaring the conclusion complete (check C),
   or pinning base rates?
4. **Small k.** At k = 1 the unknown side is worth two observations
   (confidence 0.67), and case 1 ends at 0.81, above both of its links. Is
   the uniform prior's variance meant to stay fixed while k changes?
5. **A direct rule next to a route (check H).** A trial link and a biomarker
   route are two separate lines of evidence for one conclusion, yet the route
   is reduced to a prior worth at most 0.2 observations. Is that the intended
   reading, and if not, how should the two be written so that they revise?
6. **Base rates from stored facts (check D).** In a knowledge base with many
   compounds, the inferred "without" side depends on which other facts happen
   to be stored. Should a curated knowledge base pin its rates with
   `set-base-rate`?
7. **Two-arm trials (case 3).** Is one two-sided rule with per-arm counts the
   encoding you would use? Is there a query that returns the contrast between
   the arms, not only P(event)?
