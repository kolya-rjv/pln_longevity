#!/bin/sh
# Container entrypoint: load keys from files, refuse an open API unless told otherwise, then exec the command.
#
#   PLN_API_KEYS_FILE, PLN_OPERATOR_KEYS_FILE
#       Paths (Docker/compose secrets, a systemd credential) the SERVICE reads itself and re-reads at most every
#       PLN_KEYS_FILE_RELOAD_SECONDS (pln_chat/core/key_file.py), so a key removed from the file stops working
#       without a restart. This script only checks them at start (readable, not empty, long enough); it does NOT
#       copy them into PLN_API_KEYS / PLN_OPERATOR_KEYS, which would keep a revoked key alive until a restart.
#   OPENAI_API_KEY_FILE
#       Read into OPENAI_API_KEY once, at start (the service reads it from the environment).
#   PLN_ALLOW_NO_API_KEY=1
#       Start without any API key (every route but /health, /docs, /redoc, /openapi.json open to anyone who can
#       reach the port). Off by default: the service's own default is open (config.py), this deployment's is not.
#
# To revoke an API or operator key, remove it from its file: it is refused within the reload interval.
# See deploy/README.md, "Rotating keys".
set -eu

die() { echo "entrypoint: $*" >&2; exit 64; }

# load_file VAR: VAR=<contents of the file named by VAR_FILE, joined with commas>, when VAR_FILE is set.
load_file() {
  var=$1
  eval "file=\${${var}_FILE:-}"
  [ -n "$file" ] || return 0
  [ -r "$file" ] || die "${var}_FILE=$file is not a readable file"
  value=$(grep -v '^[[:space:]]*#' "$file" | tr -d '\r' | tr '\n' ',' | tr -s ',' | sed 's/^,//; s/,$//; s/[[:space:]]//g')
  [ -n "$value" ] || die "${var}_FILE=$file holds no key"
  export "$var=$value"
  unset "${var}_FILE"
}

# file_keys VAR: the keys in the file named by VAR_FILE, comma-joined, without exporting anything; dies when
# VAR_FILE is set but unreadable or empty (the service would fail closed, which at start is a misconfiguration).
file_keys() {
  var=$1
  eval "file=\${${var}_FILE:-}"
  [ -n "$file" ] || return 0
  [ -r "$file" ] || die "${var}_FILE=$file is not a readable file"
  value=$(grep -v '^[[:space:]]*#' "$file" | tr -d '\r' | tr '\n' ',' | tr -s ',' | sed 's/^,//; s/,$//; s/[[:space:]]//g')
  [ -n "$value" ] || die "${var}_FILE=$file holds no key"
  printf '%s' "$value"
}

api_file_keys=$(file_keys PLN_API_KEYS)
operator_file_keys=$(file_keys PLN_OPERATOR_KEYS)
load_file OPENAI_API_KEY

all_keys="${PLN_API_KEY:-},${PLN_API_KEYS:-},${api_file_keys}"
if [ -z "$(echo "$all_keys" | tr -d ', ')" ]; then
  if [ "${PLN_ALLOW_NO_API_KEY:-0}" = "1" ]; then
    echo "entrypoint: WARNING: no PLN_API_KEY(S); the API is OPEN to every caller that can reach it" >&2
  else
    die "no API key: set PLN_API_KEYS_FILE (a secret) or PLN_API_KEYS, or PLN_ALLOW_NO_API_KEY=1 to run open"
  fi
fi

# A key short enough to guess is no key. 24 characters of `openssl rand -base64 24` (32 characters) is the floor.
old_ifs=$IFS
IFS=,
for key in $all_keys ${PLN_OPERATOR_KEYS:-} ${PLN_OPERATOR_KEY:-} ${operator_file_keys}; do
  [ -z "$key" ] && continue
  [ "${#key}" -ge 24 ] || die "an API or operator key is shorter than 24 characters; generate one with: openssl rand -base64 32"
done
IFS=$old_ifs

case ",${PLN_CORS_ORIGINS:-}," in
  *",*,"*) echo "entrypoint: WARNING: PLN_CORS_ORIGINS contains '*': any web page may call this API from a browser" >&2 ;;
esac
[ -z "${PLN_FORWARDED_ALLOW_IPS:-}" ] || \
  echo "entrypoint: X-Forwarded-For is trusted from: ${PLN_FORWARDED_ALLOW_IPS} (only right behind a proxy that overwrites it)" >&2

# Scratch the read-only root does not have: HOME, the cache and Gradio's upload directory live on the /tmp tmpfs.
mkdir -p "${HOME:-/tmp/home}" "${XDG_CACHE_HOME:-/tmp/cache}" "${GRADIO_TEMP_DIR:-/tmp/gradio}" 2>/dev/null || true

exec "$@"
