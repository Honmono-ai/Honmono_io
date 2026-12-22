#!/usr/bin/env bash
# Point this checkout at testnet (737) or mainnet (140).
# Usage:
#   ./scripts/set_network.sh test
#   ./scripts/set_network.sh main
#   ./scripts/set_network.sh status
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ENV_FILE="${HONMONO_ENV_FILE:-$ROOT/.env}"
EXAMPLE="$ROOT/.env.example"

TESTNET_NETUID=737
MAINNET_NETUID=140

usage() {
  echo "Usage: $0 {test|main|status}" >&2
  exit 1
}

ensure_env() {
  if [[ ! -f "$ENV_FILE" ]]; then
    if [[ -f "$EXAMPLE" ]]; then
      cp "$EXAMPLE" "$ENV_FILE"
      echo "Created $ENV_FILE from .env.example"
    else
      echo "missing $ENV_FILE and .env.example" >&2
      exit 1
    fi
  fi
}

set_kv() {
  local key="$1" value="$2"
  if grep -q "^${key}=" "$ENV_FILE" 2>/dev/null; then
    # portable in-place replace
    local tmp
    tmp="$(mktemp)"
    awk -v k="$key" -v v="$value" 'BEGIN{FS=OFS="="} $1==k{$0=k"="v} {print}' "$ENV_FILE" >"$tmp"
    mv "$tmp" "$ENV_FILE"
  else
    printf '%s=%s\n' "$key" "$value" >>"$ENV_FILE"
  fi
}

show_status() {
  ensure_env
  # shellcheck disable=SC1090
  set -a
  # Prefer current env over file for display of overrides
  # shellcheck disable=SC1091
  source "$ENV_FILE" 2>/dev/null || true
  set +a
  local net="${HONMONO_NETWORK:-unset}"
  local uid="${HONMONO_NETUID:-unset}"
  echo "env file:  $ENV_FILE"
  echo "network:   $net"
  echo "netuid:    $uid"
  case "$net/$uid" in
    test/737|testnet/737) echo "profile:   testnet (ok)" ;;
    finney/140|main/140|mainnet/140) echo "profile:   mainnet (ok)" ;;
    *) echo "profile:   custom / check values (expected test→737 or main→140)" ;;
  esac
}

apply_test() {
  ensure_env
  set_kv HONMONO_NETWORK test
  set_kv HONMONO_NETUID "$TESTNET_NETUID"
  echo "Set testnet: HONMONO_NETWORK=test HONMONO_NETUID=$TESTNET_NETUID"
  echo "btcli: use --subtensor.network test --netuid $TESTNET_NETUID"
}

apply_main() {
  ensure_env
  set_kv HONMONO_NETWORK finney
  set_kv HONMONO_NETUID "$MAINNET_NETUID"
  echo "Set mainnet: HONMONO_NETWORK=finney HONMONO_NETUID=$MAINNET_NETUID"
  echo "btcli: use --subtensor.network finney --netuid $MAINNET_NETUID"
  echo "Reminders: seal publish, sandbox image digest, merge quorum ≥2 when multi-val."
}

cmd="${1:-}"
case "$cmd" in
  test|testnet) apply_test ;;
  main|mainnet|finney) apply_main ;;
  status|"") show_status ;;
  -h|--help|help) usage ;;
  *) usage ;;
esac
