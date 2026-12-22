#!/usr/bin/env bash
# Launch and manage the hardened compiled Honmono DT validator image.
#
# Usage:
#   ./scripts/run_validator.sh                 # start mainnet validator (CPU)
#   ./scripts/run_validator.sh --gpu           # start mainnet validator (NVIDIA GPU)
#   ./scripts/run_validator.sh doctor          # run dt doctor --live inside image
#   ./scripts/run_validator.sh status          # show container status
#   ./scripts/run_validator.sh logs            # follow container logs
#   ./scripts/run_validator.sh stop            # stop & remove container
#   ./scripts/run_validator.sh pull            # pull latest image
#
# Environment overrides:
#   HONMONO_VALIDATOR_IMAGE   (default: bateesa/validatot:latest or :gpu with --gpu)
#   HONMONO_VALIDATOR_ENV     (default: /opt/honmono-validator/.env)
#   HONMONO_DATA_DIR          (default: /var/lib/honmono)
#   HONMONO_WALLET_DIR        (default: /opt/honmono-validator/wallets — MUST be outside DATA_DIR)
#   HONMONO_CONTAINER_NAME    (default: honmono-validator)

set -euo pipefail

ACTION="run"
USE_GPU=0
EXTRA_ARGS=()

while [[ $# -gt 0 ]]; do
  case "$1" in
    run|doctor|status|logs|stop|pull)
      ACTION="$1"
      shift
      ;;
    --gpu)
      USE_GPU=1
      shift
      ;;
    -h|--help)
      sed -n '2,19p' "$0" | sed 's/^# \{0,1\}//'
      exit 0
      ;;
    --)
      shift
      EXTRA_ARGS+=("$@")
      break
      ;;
    -*)
      EXTRA_ARGS+=("$1")
      shift
      ;;
    *)
      echo "Unknown command: $1" >&2
      echo "Valid commands: run | doctor | status | logs | stop | pull (or pass container args after --)" >&2
      exit 2
      ;;
  esac
done

CONTAINER_NAME="${HONMONO_CONTAINER_NAME:-honmono-validator}"
ENV_FILE="${HONMONO_VALIDATOR_ENV:-/opt/honmono-validator/.env}"
DATA_DIR="${HONMONO_DATA_DIR:-/var/lib/honmono}"
WALLET_DIR="${HONMONO_WALLET_DIR:-/opt/honmono-validator/wallets}"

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
  status)
    exec docker ps -a --filter "name=^/${CONTAINER_NAME}$" --format "table {{.Names}}\t{{.Image}}\t{{.Status}}\t{{.Ports}}"
    ;;
  logs)
    exec docker logs -f --tail 100 "$CONTAINER_NAME"
    ;;
  stop)
    exec docker rm -f "$CONTAINER_NAME"
    ;;
esac

# F4: Refuse overlapping mounts where read-only wallet dir sits inside read-write DATA_DIR.
DATA_NORM="${DATA_DIR%/}"
WALLET_NORM="${WALLET_DIR%/}"
if [[ "$WALLET_NORM" == "$DATA_NORM" || "$WALLET_NORM" == "${DATA_NORM}/"* ]]; then
  echo "ERROR: HONMONO_WALLET_DIR ($WALLET_DIR) must be outside read-write HONMONO_DATA_DIR ($DATA_DIR)" >&2
  echo "Move your hotkey-only wallet folder to /opt/honmono-validator/wallets so /wallets:ro stays isolated." >&2
  exit 1
fi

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
