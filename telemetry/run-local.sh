#!/usr/bin/env bash
# Mentor stack without Docker: Prometheus + Grafana against :9108 metrics.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")" && pwd)"
BIN="$ROOT/bin"
DATA="$ROOT/.local-data"
mkdir -p "$DATA/prometheus" "$DATA/grafana"

export GF_SECURITY_ADMIN_USER="${GF_SECURITY_ADMIN_USER:-admin}"
export GF_SECURITY_ADMIN_PASSWORD="${GF_SECURITY_ADMIN_PASSWORD:-admin}"
export GF_AUTH_ANONYMOUS_ENABLED=true
export GF_AUTH_ANONYMOUS_ORG_ROLE=Viewer
export GF_USERS_DEFAULT_THEME=dark
export GF_SERVER_HTTP_PORT=3000
export GF_PATHS_PROVISIONING="$ROOT/grafana-local/provisioning"
export GF_PATHS_DATA="$DATA/grafana"
export GF_PATHS_LOGS="$DATA/grafana/logs"
export GF_PATHS_PLUGINS="$DATA/grafana/plugins"
mkdir -p "$GF_PATHS_LOGS" "$GF_PATHS_PLUGINS"

if ! curl -sf "http://127.0.0.1:9108/metrics" >/dev/null; then
  echo "warn: no metrics on :9108 yet — start miner/validator with HONMONO_DT_METRICS_PORT=9108" >&2
fi

if ! curl -sf "http://127.0.0.1:9090/-/ready" >/dev/null 2>&1; then
  echo "starting prometheus :9090"
  nohup "$BIN/prometheus" \
    --config.file="$ROOT/prometheus.local.yml" \
    --storage.tsdb.path="$DATA/prometheus" \
    --web.listen-address=127.0.0.1:9090 \
    >"$DATA/prometheus.log" 2>&1 &
  echo $! >"$DATA/prometheus.pid"
fi

if ! curl -sf "http://127.0.0.1:3000/login" >/dev/null 2>&1; then
  echo "starting grafana :3000"
  nohup "$BIN/grafana-dist/bin/grafana" server \
    --homepath "$BIN/grafana-dist" \
    --config "$BIN/grafana-dist/conf/defaults.ini" \
    >"$DATA/grafana.log" 2>&1 &
  echo $! >"$DATA/grafana.pid"
fi

for i in $(seq 1 40); do
  g=$(curl -sf -o /dev/null -w "%{http_code}" http://127.0.0.1:3000/login || echo 000)
  p=$(curl -sf -o /dev/null -w "%{http_code}" http://127.0.0.1:9090/-/ready || echo 000)
  if [ "$g" = "200" ] && [ "$p" = "200" ]; then
    echo "ready grafana=http://127.0.0.1:3000  prometheus=http://127.0.0.1:9090"
    echo "dashboard: http://127.0.0.1:3000/d/honmono-dt"
    exit 0
  fi
  sleep 1
done
echo "timeout waiting for grafana/prometheus" >&2
tail -20 "$DATA/grafana.log" "$DATA/prometheus.log" >&2 || true
exit 1
