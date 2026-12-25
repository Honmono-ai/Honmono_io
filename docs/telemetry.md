# Telemetry (mentor stack)

Honmono DT monitoring follows **Templar / Covenant**: Prometheus scrape + Grafana panels, optional Weights & Biases.

Grafana covers window metrics. Miner eligibility is handled by the admin and is not part of this telemetry stack.

Networks: testnet **737**, mainnet **140** ([networks.md](networks.md)). Prometheus `netuid` labels in `telemetry/prometheus*.yml` default to `737`; change when scraping mainnet.

## Stack

| Piece | Role |
|---|---|
| `prometheus_client` | Exposes `/metrics` on miners & validators (`:9108`) |
| Prometheus | Scrapes window counters, MCC, shares, scores |
| Grafana | Templar-style panels (bundled dashboard) |
| WandB (optional) | Per-window train / MCC curves |

## Quick start

```bash
# subnet venv
pip install -e '.[telemetry]'

# DT nodes emit metrics by default (HONMONO_DT_PROMETHEUS=1)
export HONMONO_DT_METRICS_PORT=9108
honmono dt validator-live …   # starts metrics HTTP server
honmono dt miner-live …

# observability (Docker)
cd telemetry && docker compose up -d
open http://127.0.0.1:3000   # admin/admin — dashboard "Honmono DT (Templar-style)"

# or without Docker (native Prometheus + Grafana binaries under telemetry/bin)
./telemetry/run-local.sh
open http://127.0.0.1:3000/d/honmono-dt
```

Optional WandB:

```bash
export HONMONO_DT_WANDB=1
export HONMONO_DT_WANDB_PROJECT=honmono-dt
wandb login
```

## Metrics

- `honmono_dt_holdout_mcc{lane,which}` — parent / next MCC  
- `honmono_dt_miner_score{lane,hotkey}` / `honmono_dt_miner_share{…}`  
- `honmono_dt_miners_scored|paid|blocked`  
- `honmono_dt_windows_total{role,status}`  
- `honmono_dt_published_total` / `honmono_dt_consensus_total`  
- `honmono_dt_round` / `honmono_dt_miner_train_steps`

## Eligibility

The admin will allow miners before they can be paid. Validators pull that gate each window from the API. Grafana shows `honmono_dt_miners_blocked` plus the reward leaderboard tables.

```bash
export HONMONO_API_URL=https://api.honmono.io
export HONMONO_VALIDATOR_TOKEN=<your-validator-token>
# optional cache path (written after each successful pull)
export HONMONO_DT_ALLOWLIST_PATH=~/.honmono/dt_allowlist.json
```

## Leaderboard

| Surface | Path |
|---|---|
| DT reward board (rewarded / scored / blocked) | `GET /v1/dt/leaderboard` · `GET /v1/admin/dt/leaderboard` |
| Public cache (auto-filled on round ingest) | `GET /v1/leaderboard` |
| Grafana tables | Overall dashboard → **Reward leaderboard** |
