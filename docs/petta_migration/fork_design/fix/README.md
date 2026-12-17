# fix/: the fix phase of the pln chainer (2026-10-24)

* `NOTES.md`: the 18 findings of the two reviews (engineering and semantics lenses), each reproduced and fixed or explained, the null-convention decision, before/after measurements, the mutation check and the verification runs.
* `COST_MODEL.md`: what a `PLN.Derive` run costs, the model fitted to 19 graphs, and what the chainer refuses up front.
* `results/calib2.txt`: the lines of the calibration run.

The original measurement scripts are available under `probes/` in commit
`f363e71`. That revision includes the runtime selector the experiments used.
