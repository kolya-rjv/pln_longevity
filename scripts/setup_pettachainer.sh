#!/bin/sh
# Install PeTTaChainer (Roman Treutlein's chainer) and the PeTTa it needs, beside the service's own engine.
#
#   bash scripts/setup_pettachainer.sh            # into <repo>/.petta_chainer
#   PETTACHAINER_HOME=/opt/petta_chainer bash scripts/setup_pettachainer.sh
#
# This is optional. Nothing in the service needs it unless a request names the truth-value policy `pettachainer`
# (pln_chat/core/pettachainer_runtime.py), which is refused with a clear error while this has not been run.
#
# It does NOT touch .petta/PeTTa, the service's pinned engine (scripts/setup_petta.sh). PeTTaChainer needs a PeTTa 25
# commits ahead of ours, from another repository, so the two live in separate directories and never share a process:
#
#   $PETTACHAINER_HOME/PeTTa                    PeTTa at PETTACHAINER_PETTA_SHA
#   $PETTACHAINER_HOME/repos/PeTTaChainer       PeTTaChainer at PETTACHAINER_SHA; its pyproject.toml points at ../../PeTTa
#   $PETTACHAINER_HOME/repos/PeTTaChainer/.venv its own Python 3.10 environment, built by uv from its uv.lock
#   $PETTACHAINER_HOME/bootstrap                a virtual environment that holds uv only
#   $PETTACHAINER_HOME/python, cache            the CPython uv downloads, uv's cache and the chainer's load cache: nothing
#                                               lands in ~
#   $PETTACHAINER_HOME/INSTALLED                written last: the commits and versions of a finished install
#
# The commits are in scripts/pettachainer.pins. Needs git, swipl (9.3 or later), a C compiler (janus-swi is built from
# source against that swipl) and network access to github.com and pypi.org.
set -eu
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
. "$ROOT/scripts/pettachainer.pins"
HOME_DIR="${PETTACHAINER_HOME:-$ROOT/.petta_chainer}"
PYTHON="${PYTHON:-python3}"

case "$HOME_DIR" in
  "$ROOT/.petta"|"$ROOT/.petta"/*)
    echo "PETTACHAINER_HOME must not be inside .petta: that directory is the service's own pinned PeTTa." >&2
    exit 1;;
esac
if ! command -v swipl >/dev/null || ! swipl -q -f none -g 'current_prolog_flag(version, V), V >= 90300' -t halt; then
  echo "Install SWI-Prolog 9.3 or later and put swipl on PATH before running setup." >&2
  exit 1
fi

mkdir -p "$HOME_DIR/repos"
HOME_DIR="$(cd "$HOME_DIR" && pwd)"
rm -f "$HOME_DIR/INSTALLED"

fetch_at() {  # fetch_at <directory> <repository> <commit>
  if [ ! -d "$1/.git" ]; then
    git clone --no-checkout "$2" "$1"
  fi
  if ! git -C "$1" cat-file -e "$3^{commit}" 2>/dev/null; then
    git -C "$1" fetch origin "$3"
  fi
  git -C "$1" checkout --quiet --detach "$3"
}
fetch_at "$HOME_DIR/PeTTa" "$PETTACHAINER_PETTA_REPO" "$PETTACHAINER_PETTA_SHA"
fetch_at "$HOME_DIR/repos/PeTTaChainer" "$PETTACHAINER_REPO" "$PETTACHAINER_SHA"

if [ ! -x "$HOME_DIR/bootstrap/bin/uv" ] || \
   [ "$("$HOME_DIR/bootstrap/bin/uv" --version | awk '{print $2}')" != "$PETTACHAINER_UV_VERSION" ]; then
  "$PYTHON" -m venv "$HOME_DIR/bootstrap"
  "$HOME_DIR/bootstrap/bin/pip" install --quiet "uv==$PETTACHAINER_UV_VERSION"
fi

# uv builds the environment from uv.lock (--frozen: the lock is not rewritten). The lock records PeTTa as the path
# ../../PeTTa and no commit, which is why the layout above is fixed and the PeTTa commit is pinned here.
( cd "$HOME_DIR/repos/PeTTaChainer" &&
  UV_CACHE_DIR="$HOME_DIR/cache/uv" UV_PYTHON_INSTALL_DIR="$HOME_DIR/python" \
    "$HOME_DIR/bootstrap/bin/uv" sync --frozen )

# Load the chainer once. This proves the install and fills its load cache, so the first request that asks for the policy
# starts the chainer in about 1.5 s and not in about 17 s. The cache is inside the install directory, never under ~.
CHAINER_PYTHON="$HOME_DIR/repos/PeTTaChainer/.venv/bin/python"
( cd "$HOME_DIR" &&
  PETTA_LOAD_CACHE="$HOME_DIR/cache/petta_loads" HOME="$HOME_DIR" XDG_CACHE_HOME="$HOME_DIR/cache" \
    "$CHAINER_PYTHON" -I -c 'from pettachainer import PeTTaChainer; PeTTaChainer()' >/dev/null 2>"$HOME_DIR/load.log" ) || {
  echo "PeTTaChainer's environment was built but the chainer does not load: see $HOME_DIR/load.log" >&2
  exit 1
}
{
  echo "PETTACHAINER_SHA=$(git -C "$HOME_DIR/repos/PeTTaChainer" rev-parse HEAD)"
  echo "PETTACHAINER_PETTA_SHA=$(git -C "$HOME_DIR/PeTTa" rev-parse HEAD)"
  echo "UV=$("$HOME_DIR/bootstrap/bin/uv" --version | awk '{print $2}')"
  echo "PYTHON=$("$CHAINER_PYTHON" -c 'import platform; print(platform.python_version())')"
  echo "JANUS_SWI=$("$CHAINER_PYTHON" -c 'import importlib.metadata as m; print(m.version("janus-swi"))')"
  echo "SWIPL=$(swipl --version)"
} > "$HOME_DIR/INSTALLED"
printf 'PeTTaChainer at %s (%s)\n' "$HOME_DIR/repos/PeTTaChainer" "$PETTACHAINER_SHA"
printf 'its PeTTa    at %s (%s)\n' "$HOME_DIR/PeTTa" "$PETTACHAINER_PETTA_SHA"
