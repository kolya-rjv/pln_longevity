#!/bin/sh
# Run the example pages' case files in PeTTaChainer at k = 800 and k = 1 and keep the answers.
#
#   scripts/atlas/examples/run_chainer_cases.sh /path/to/PeTTaChainer
#
# The checkout must already be installed (uv sync --frozen), with PeTTa as its sibling at ../../PeTTa, as
# docs/pettachainer_spike/RESULTS.md describes. Nothing is written into it. The case files are
# docs/pln_examples/chainer/cases/*.metta (written by `python -m scripts.atlas.examples.build --cases`); the answers go
# to docs/pln_examples/chainer/output/k800.txt and k1.txt, which the page builder reads. Each file runs in its own
# process per k, because k is process-wide.
set -eu
[ $# -eq 1 ] || { echo "usage: $0 /path/to/PeTTaChainer" >&2; exit 2; }
CHAINER="$(cd "$1" && pwd)"
HERE="$(cd "$(dirname "$0")/../../../docs/pln_examples/chainer" && pwd)"
PETTA="$CHAINER/.venv/bin/petta"
[ -x "$PETTA" ] || { echo "missing $PETTA: run uv sync --frozen in $CHAINER" >&2; exit 2; }

WORK="$(mktemp -d "${TMPDIR:-/tmp}/pln_examples_chainer.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$HERE/output"

for K in 800 1; do
  OUT="$WORK/k$K.txt"
  {
    echo "; k = $K"
    echo "; PeTTaChainer $(git -C "$CHAINER" rev-parse HEAD)"
    echo "; PeTTa        $(git -C "$CHAINER/../../PeTTa" rev-parse HEAD)"
    echo "; $(swipl --version)"
  } > "$OUT"
  for CASE in "$HERE"/cases/*.metta; do
    RUN="$WORK/$(basename "$CASE" .metta)_k$K.metta"
    {
      echo "!(import! &self $CHAINER/pettachainer/metta/petta_chainer)"
      echo "!(set-evidence-confidence-k $K)"
      cat "$CASE"
    } > "$RUN"
    echo "; $(basename "$CASE")" >> "$OUT"
    # Answers are the lines the case files print; everything else is the compiler's listing of what it stored.
    # Every println must come back.
    "$PETTA" "$RUN" -s 2> "$WORK/stderr.txt" | grep '^(ANS ' > "$WORK/answers.txt" || true
    WANT="$(grep -c '^!(println! (ANS ' "$CASE")"
    GOT="$(grep -c '' "$WORK/answers.txt" || true)"
    if [ "$GOT" -ne "$WANT" ]; then
      echo "$(basename "$CASE") at k = $K: $GOT of $WANT answers; stderr follows" >&2
      cat "$WORK/stderr.txt" >&2
      exit 1
    fi
    cat "$WORK/answers.txt" >> "$OUT"
  done
done
# Both runs succeeded: only now replace the saved answers.
for K in 800 1; do
  cp "$WORK/k$K.txt" "$HERE/output/k$K.txt"
  echo "wrote $HERE/output/k$K.txt"
done
