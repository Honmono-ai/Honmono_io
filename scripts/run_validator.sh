#!/usr/bin/env bash
# Launch and manage the hardened compiled Honmono DT validator image.
#
# Usage:
#   ./scripts/run_validator.sh                 # start mainnet validator (CPU)
#   ./scripts/run_validator.sh --gpu           # start mainnet validator (NVIDIA GPU)
#   ./scripts/run_validator.sh doctor          # run dt doctor --live inside image
#   ./scripts/run_validator.sh logs            # follow container logs
#   ./scripts/run_validator.sh stop            # stop & remove container
#   ./scripts/run_validator.sh pull            # pull latest image
#
# Environment overrides:
#   HONMONO_VALIDATOR_IMAGE   (default: bateesa/validatot:latest or :gpu with --gpu)
#   HONMONO_VALIDATOR_ENV     (default: /opt/honmono-validator/.env)
#   HONMONO_DATA_DIR          (default: /var/lib/honmono)
#   HONMONO_WALLET_DIR        (default: /var/lib/honmono/wallets)
#   HONMONO_CONTAINER_NAME    (default: honmono-validator)

set -euo pipefail

ACTION="run"
USE_GPU=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    run|doctor|logs|stop|pull)
      ACTION="$1"
      shift
      ;;
    --gpu)
      USE_GPU=1
      shift
      ;;
    -h|--help)
      sed -n '2,18p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    *)
      EXTRA_ARGS+=("$1")
      shift
      ;;
  esac
done

CONTAINER_NAME="${HONMONO_CONTAINER_NAME:-honmono-validator}"
ENV_FILE="${HONMONO_VALIDATOR_ENV:-/opt/honmono-validator/.env}"
DATA_DIR="${HONMONO_DATA_DIR:-/var/lib/honmono}"
WALLET_DIR="${HONMONO_WALLET_DIR:-/var/lib/honmono/wallets}"

if [[ -n "${HONMONO_VALIDATOR_IMAGE:-}" ]]; then
  IMAGE="${HONMONO_VALIDATOR_IMAGE}"
elif [[ "$USE_GPU" -eq 1 ]]; then
  IMAGE="bateesa/validatot:gpu"
else
  IMAGE="bateesa/validatot:latest"
fi

case "$ACTION" in
  pull)
    exec docker pull "$IMAGE"
    ;;
  logs)
    exec docker logs -f --tail 100 "$CONTAINER_NAME"
    ;;
  stop)
    exec docker rm -f "$CONTAINER_NAME"
    ;;
esac

if [[ ! -f "$ENV_FILE" ]]; then
  echo "Missing env file: $ENV_FILE" >&2
  echo "Create it with HONMONO_VALIDATOR_TOKEN and HONMONO_DT_HOLDOUT_SECRET (chmod 600)." >&2
  exit 1
fi

COMMON_FLAGS=(
  --read-only
  --cap-drop=ALL
  --security-opt=no-new-privileges:true
  --shm-size=2g
  --tmpfs /tmp:rw,noexec,nosuid,size=2g
  --env-file "$ENV_FILE"
  -v "${DATA_DIR}:/var/lib/honmono"
  -v "${WALLET_DIR}:/wallets:ro"
)

if [[ "$USE_GPU" -eq 1 ]]; then
  COMMON_FLAGS+=(--gpus all -e HONMONO_DT_DEVICE=cuda)
fi

if [[ "$ACTION" == "doctor" ]]; then
  exec docker run --rm "${COMMON_FLAGS[@]}" "$IMAGE" dt doctor --live "${EXTRA_ARGS[@]}"
fi

docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true

docker run -d \
  --name "$CONTAINER_NAME" \
  --restart unless-stopped \
  --log-driver json-file \
  --log-opt max-size=50m \
  --log-opt max-file=5 \
  -p 127.0.0.1:9108:9108 \
  "${COMMON_FLAGS[@]}" \
  "$IMAGE" \
  "${EXTRA_ARGS[@]}"

echo "Started $CONTAINER_NAME using $IMAGE. Follow logs with: docker logs -f $CONTAINER_NAME"
