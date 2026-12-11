#!/bin/sh
# Run the case files in PeTTaChainer at k = 800 and k = 1 and keep the answers.
#
#   docs/pettachainer_spike/run_cases.sh /path/to/PeTTaChainer
#
# The checkout must already be installed (uv sync --frozen), with PeTTa as its
# sibling at ../../PeTTa, as RESULTS.md describes. Nothing is written into it.
# Each case runs in its own process, because k is process-wide. The answers go
# to output/k800.txt and output/k1.txt next to this script.
set -eu
[ $# -eq 1 ] || { echo "usage: $0 /path/to/PeTTaChainer" >&2; exit 2; }
CHAINER="$(cd "$1" && pwd)"
HERE="$(cd "$(dirname "$0")" && pwd)"
PETTA="$CHAINER/.venv/bin/petta"
[ -x "$PETTA" ] || { echo "missing $PETTA: run uv sync --frozen in $CHAINER" >&2; exit 2; }

WORK="$(mktemp -d "${TMPDIR:-/tmp}/pettachainer_spike.XXXXXX")"
trap 'rm -rf "$WORK"' EXIT
mkdir -p "$HERE/output"

for K in 800 1; do
  OUT="$HERE/output/k$K.txt"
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
    # Answers are the lines our case files print; everything else is the
    # compiler's listing of what it stored. Every println must come back.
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
  echo "wrote $OUT"
done
