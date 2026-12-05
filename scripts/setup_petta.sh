#!/bin/sh
# Install the PeTTa source used by pln_chat. The PLN library ships in vendor/pln_fork.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
PETTA_SHA=fea83178af3722666d2948d074591d10a3134f56
checkout="$ROOT/.petta/PeTTa"

if ! command -v swipl >/dev/null || ! swipl -q -f none -g 'current_prolog_flag(version, V), V >= 90300' -t halt; then
  echo "Install SWI-Prolog 9.3 or later and put swipl on PATH before running setup." >&2
  exit 1
fi
swipl --version
if [ ! -d "$checkout/.git" ]; then
  mkdir -p "$ROOT/.petta"
  git clone --no-checkout https://github.com/trueagi-io/PeTTa.git "$checkout"
fi
if ! git -C "$checkout" cat-file -e "$PETTA_SHA^{commit}" 2>/dev/null; then
  git -C "$checkout" fetch origin "$PETTA_SHA"
fi
git -C "$checkout" checkout --quiet --detach "$PETTA_SHA"
printf 'PeTTa at %s (%s)\n' "$checkout" "$PETTA_SHA"
