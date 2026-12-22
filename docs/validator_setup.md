# Running a Honmono validator

Start-to-finish mainnet guide: [README_VALIDATOR.md](README_VALIDATOR.md).

Product path is **DT** (mechanism **1.5.0-dt**): score miner weight updates on a private local holdout, reach median input-agreement consensus with peers, merge the top 10, publish `θ`, and set combined chain weights once per window.

Set `HONMONO_NETWORK` + `HONMONO_NETUID` for the chain you validate:

| Network | Values |
|---|---|
| Testnet | `HONMONO_NETWORK=test`, `HONMONO_NETUID=737` |
| Mainnet | `HONMONO_NETWORK=finney`, `HONMONO_NETUID=140` |

```bash
./scripts/set_network.sh test   # or main
```

Default in code is `HONMONO_NETUID=0` (unset). See [networks.md](networks.md).

## Requirements

| | |
|---|---|
| Machine | 8 CPU cores, 32 GB RAM, NVMe for store + holdout. GPU (`HONMONO_DT_DEVICE=cuda`) recommended on mainnet when scoring 10+ updates across all 3 lanes |
| Software | Python ≥3.10, Docker if you use the compose stack |
| Access | Hotkey with enough stake for a validator permit |
| HF | `HONMONO_DT_HF_REPO=honmonolabo/monodetector` (**read-only** on non-owner validators; only publisher hosts need `HONMONO_DT_HF_TOKEN`) |
| Holdout | Local private `HONMONO_DT_HOLDOUT_ROOT` + local `HONMONO_DT_HOLDOUT_SECRET` (rotated per validator hotkey; no shared secret required; never on miners) |
| Quorum | `HONMONO_DT_MERGE_QUORUM=2` with ≥2 validators (solo/test: `1`) |
| API | `HONMONO_API_URL` + your individual `HONMONO_VALIDATOR_TOKEN` (used for allowlist pull, signed receipt relay, and round reporting; keep bootstrap token on the owner host only) |

## Install

```bash
btcli subnet register --netuid "${HONMONO_NETUID:-737}" --subtensor.network "${HONMONO_NETWORK:-test}" \
  --wallet.name <coldkey> --wallet.hotkey <hotkey>

git clone https://github.com/Honmono-ai/Honmono_io && cd Honmono_io
cp .env.example .env
./scripts/set_network.sh test
# Required in .env for live DT:
#   HONMONO_DT_HF_REPO=honmonolabo/monodetector
#   # HONMONO_DT_HF_TOKEN=…   # publisher/owner host ONLY
#   HONMONO_DT_HOLDOUT_ROOT=/var/lib/honmono/holdout
#   HONMONO_DT_HOLDOUT_SECRET=<your-local-private-secret>
#   HONMONO_API_URL=https://api.honmono.io
#   HONMONO_VALIDATOR_TOKEN=<your-validator-token>

pip install -e '.[chain,torch]'
honmono dt doctor --live
honmono chain doctor --wallet.name <coldkey> --wallet.hotkey <hotkey>
```

Canonical HF repo (public `θ` mirror): [`honmonolabo/monodetector`](https://huggingface.co/honmonolabo/monodetector).

## Run (Hardened Docker Image — Recommended)

`bateesa/validatot:latest` (CPU) and `bateesa/validatot:gpu` (CUDA 12.4) ship with all mainnet defaults baked in (`netuid=140`, `finney`, `api.honmono.io`, `honmonolabo/monodetector`, quorum `2`). See [README_VALIDATOR.md](README_VALIDATOR.md) for full steps:

```bash
# Verify readiness
docker run --rm --read-only --cap-drop=ALL --security-opt=no-new-privileges:true \
  --shm-size=2g --tmpfs /tmp:rw,noexec,nosuid,size=2g \
  --env-file /opt/honmono-validator/.env \
  -v /var/lib/honmono:/var/lib/honmono \
  -v /var/lib/honmono/wallets:/wallets:ro \
  bateesa/validatot:latest dt doctor --live

# Start mainnet validator (CPU; add --gpus all -e HONMONO_DT_DEVICE=cuda and :gpu for GPU)
docker run -d --name honmono-validator --restart unless-stopped \
  --read-only --cap-drop=ALL --security-opt=no-new-privileges:true \
  --shm-size=2g --tmpfs /tmp:rw,noexec,nosuid,size=2g \
  -p 127.0.0.1:9108:9108 \
  --env-file /opt/honmono-validator/.env \
  -v /var/lib/honmono:/var/lib/honmono \
  -v /var/lib/honmono/wallets:/wallets:ro \
  bateesa/validatot:latest
```

Or via Docker Compose:

```bash
docker compose -f docker/docker-compose.validator.yml up -d
```

Or from source:

```bash
honmono validator run --home /var/lib/honmono/validator
```

Do **not** run three separate single-lane `validator-live` processes on one wallet; they compete for the 100-block `set_weights` rate limit.

## What the loop does

See [flow.md](flow.md). Short version each 360-block window (score phase: blocks 300–359):

1. Sync metagraph and read commitments strictly (chain read failure retries without marking the window handled).
2. Sync `θ_t` from on-chain `dg2` **first**, then build this validator's private rotated holdout & gate batches for that exact round.
3. Pull in-window `dt2`/`dt1` commits (`commit_block >= put_start`, `window == widx`) from registered hotkeys; pre-check file sizes, pin HF revision, download only `model.safetensors` + `manifest.json`, and verify `manifest.hotkey == committing_hotkey` and the combined digest.
4. Score once per window in a single forward pass with cached parent metrics (`L(θ) − L(θ + β·Δ) + 0.5·ΔMCC + 0.25·Δmask`); apply soft 512 px loss-only PoC, fail-closed allowlist, anti-copy (pairwise `cosine ≥ 0.90` + subspace `cosine ≥ 0.965` + stalled-round sketches), and anti-Sybil (1 hotkey/coldkey, best score wins).
5. Cache pending state across `await` polls (no re-scoring or re-slashing). Relay signed receipts via `honmono-api` (`POST/GET /v1/admin/dt/receipt[s]`), reconcile stake-majority update set + symmetric median rounded scores via immutable `raw_scores`, and merge **top 10** in sorted hotkey order.
6. Gate on the separate rotated split (`ΔMCC ≥ −0.05`) + serving smoke test; publisher hosts push `θ_{t+1}` to HF and commit non-regressing multi-lane `dg2`.
7. Once all 3 lanes reach final status, submit combined `set_weights` **once per window** (1/3 per published lane; unpublished/diverged lanes burn 1/3) and `POST /v1/admin/dt/round`.
8. Refresh customer serving via `honmono dt serve-global` when cutting over traffic:

```bash
honmono dt serve-global --global ./dt-store/global/scan/rN --lane scan --out serving.json \
  --materialize ./serving-pkg --hf-repo honmonolabo/monodetector
```

## Telemetry

Prometheus / Grafana: [telemetry.md](telemetry.md).
