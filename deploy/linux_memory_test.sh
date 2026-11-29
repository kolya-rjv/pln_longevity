#!/bin/sh
# The Linux memory test: is a PeTTa child walled by RLIMIT_AS, is a memory bomb stopped with kind="memory", does the
# parent survive, and does the cgroup cap hold the whole pool? Prints PASS/FAIL/SKIP lines; exits 0 only when no
# check failed.
#
#   docker compose -f deploy/docker-compose.yml exec pln /app/deploy/linux_memory_test.sh     # in the container
#   PYTHON=/opt/pln-longevity/.venv/bin/python deploy/linux_memory_test.sh                   # any Linux host
#   ALLOW_NON_LINUX=1 PYTHON=../pln_longevity/.venv/bin/python deploy/linux_memory_test.sh   # macOS: watchdog only
#
# Environment:
#   PYTHON           interpreter with the service's dependencies (default: python3 on PATH; the image's venv)
#   HEALTH_URL       also GET this /health at the end (default inside the image: http://127.0.0.1:$PLN_API_PORT/health;
#                    empty elsewhere). The server must have answered it AFTER the bombs, from the same cgroup.
#   ALLOW_NON_LINUX  1: run on a non-Linux host, where the RLIMIT_AS checks are SKIPPED, not FAILED
#   any further arguments go to memory_probe.py (e.g. --no-wall-petta, --limit-mb 256)
#
# Run it while the service is idle: the bombs take up to ~1.3 GB for a second, in the same cgroup as the server.
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
PYTHON=${PYTHON:-python3}

echo "INFO kernel: $(uname -srm)"
probe_args=""
if [ "$(uname -s)" != "Linux" ]; then
  if [ "${ALLOW_NON_LINUX:-0}" != "1" ]; then
    echo "FAIL platform: $(uname -s) is not Linux; set ALLOW_NON_LINUX=1 to run the watchdog-only checks here"
    exit 1
  fi
  echo "INFO not Linux: RLIMIT_AS is not available here (macOS answers a finite RLIMIT_AS with EINVAL); watchdog only"
else
  probe_args="--require-linux"
  if [ -f /sys/fs/cgroup/cgroup.controllers ]; then
    echo "INFO cgroup v2; memory.max=$(cat /sys/fs/cgroup/memory.max 2>/dev/null || echo '?')" \
         "memory.swap.max=$(cat /sys/fs/cgroup/memory.swap.max 2>/dev/null || echo '?')" \
         "pids.max=$(cat /sys/fs/cgroup/pids.max 2>/dev/null || echo '?')"
  else
    echo "INFO cgroup v1 or none; memory.limit_in_bytes=$(cat /sys/fs/cgroup/memory/memory.limit_in_bytes 2>/dev/null || echo '?')"
  fi
  echo "INFO this shell: RLIMIT_AS=$(ulimit -v) (KB; the parent must stay unlimited, only children are walled)"
fi
if command -v swipl >/dev/null 2>&1; then
  echo "INFO $(swipl --version)"
else
  echo "INFO swipl not on PATH (janus loads libswipl directly; PeTTa still needs SWI-Prolog >= 9.3)"
fi

if [ -z "${HEALTH_URL+x}" ] && [ -n "${PLN_API_PORT:-}" ] && [ -f /app/deploy/entrypoint.sh ]; then
  HEALTH_URL="http://127.0.0.1:${PLN_API_PORT}/health"
fi
if [ -n "${HEALTH_URL:-}" ]; then
  # shellcheck disable=SC2086  # probe_args is a list of flags, split on purpose
  exec "$PYTHON" "$HERE/memory_probe.py" $probe_args --health-url "$HEALTH_URL" "$@"
fi
# shellcheck disable=SC2086
exec "$PYTHON" "$HERE/memory_probe.py" $probe_args "$@"
