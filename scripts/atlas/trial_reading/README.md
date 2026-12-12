# What the readers of the trial outcomes were given

Item D1 (`docs/atlas_pln/eval/TRIAL_OUTCOMES.md`). The trials drawn from the registry were read by a model, never by a
text rule. These are the written guides the readers worked from and the kits that printed the records for them, kept
as they were used so that the reading can be repeated or questioned.

- `GUIDE_FIRST.md`, `kit_first.py`: the first pass (one reader per batch, from the registry record without any result:
  drop with a reason, or keep) and the blind check of a seeded sample of the drops.
- `GUIDE_FULL.md`, `kit_full.py`: the full reading (two readers per batch, blind to each other: all criteria again on
  the full record, then the label from the posted results or a linked abstract, with the sentence it rests on).
  `kit_full.py check` verifies that every quoted sentence is in the source it names; `scripts/atlas/trial_outcomes.py
  check` runs the same comparison on the finished file.

The guides are verbatim. The command lines in them name the session's working copy of the kit
(`/private/tmp/.../trials/kit_full.py`); the same file is `kit_full.py` here. Each reader's answers, the first-pass
decisions, the check sample and the rulings on the differences are in `data/atlas/trial_outcomes.json`.

To read a further scope: `python scripts/atlas/trial_outcomes.py draw --scope N`, print the batches with `kit_first.py
make`, have them read, `fetch` the kept trials, print them with `kit_full.py make`, have them read twice, write the
rulings, and `build --reading <folder>`. Two things are written for scope 1 only and need a change first: `kit_full.py`
names the scope's areas and snapshot file in its constants (`SCOPE_AREAS`, `draw_scope1.json`), and the guides list the
cardiovascular areas; and `build` assembles one scope, so joining a second scope's trials into the data file is still
to be written.
