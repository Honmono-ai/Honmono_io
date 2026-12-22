<p align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../assets/logo.svg" />
    <img src="../assets/logo.png" alt="Honmono" width="64" />
  </picture>
</p>

# Honmono Validator Guide

Score miner updates on your private holdout, reach median consensus with peer validators, merge the top 10 into `θ_{t+1}`, and set combined chain weights automatically.

- **Mainnet:** netuid **140** (`finney`) · **Testnet:** netuid **737** (`test`)
- **Docker image:** `bateesa/validatot:latest` (CPU) · `bateesa/validatot:gpu` (NVIDIA CUDA 12.4)
- **Published weights:** [honmonolabo/monodetector](https://huggingface.co/honmonolabo/monodetector) · **Miner guide:** [README_MINER.md](README_MINER.md)

## Benefits & Advantages

- **Zero-config mainnet Docker image:** `bateesa/validatot:latest` ships as a hardened, compiled, shell-less container (`uid 10001`, `--read-only`) with all mainnet defaults baked in (`netuid=140`, `finney`, `honmonolabo/monodetector`, `https://api.honmono.io`, quorum `2`). Supply only your token, private holdout secret, wallet, and holdout mount.
- **One process for all 3 lanes:** Handles `scan`, `photo`, and `digital`, burns unpublished thirds, sets weights **once per window**, and runs `Keeper` (retrying refused newest vectors after the 100-block limit).
- **No shared Hugging Face write token & permissionless permit voting:** Validators run **read-only** on Hugging Face and exchange sr25519-signed receipts (covering final payout `shares` and full `params_digest`) via `api.honmono.io`. Any validator with an on-chain `validator_permit` can vote (`POST /v1/dt/receipt`) and audit all votes (`GET /v1/dt/receipts`) without requiring an owner-issued token (`HONMONO_VALIDATOR_TOKEN` is optional for authenticated admin endpoints). Median reconciliation caps any single validator's weight at 45% and requires rough agreement; every non-genesis model (`round >= 1`) requires validator quorum and applies only at window boundaries.
- **Independent private holdout & fast scoring:** Keep your own local holdout and local secret (rotated per hotkey). Single-pass evaluation + cached parent metrics (**4.8× fewer forwards total**); pending consensus polls never re-score or re-slash.
- **Hardened against gaming:** Strict committing-hotkey/manifest binding, pinned size-checked downloads (`≤1.25×` parent weights, `model.safetensors` + `manifest.json` only, auto-pruned), pairwise (`≥0.90`) + subspace (`≥0.965`) anti-copy, and fail-closed allowlist.

## Requirements

| Item | Requirement |
|---|---|
| Machine | Docker + 6+ CPU cores, 12–32 GB RAM, NVMe — **NVIDIA GPU (`bateesa/validatot:gpu`) recommended for large mainnet subnets** |
| Wallet | Registered hotkey on netuid **140** (or **737** testnet) with `validator_permit = true` (mount hotkey + `coldkeypub.txt` only — never copy private coldkeys) |
| API token | Optional `HONMONO_VALIDATOR_TOKEN` (from `https://honmono.io/admin` → **Validator tokens**); any permitted validator can also vote permissionlessly via sr25519 on `POST /v1/dt/receipt` |
| Holdout | Local private `/var/lib/honmono/holdout` (`{scan,photo,digital}/{authentic,forged,masks}`, ≥256 pages — **1,000+ pages recommended** so scoring & disjoint gate splits rotate cleanly @ 512 px) + local `HONMONO_DT_HOLDOUT_SECRET` |
| PoC corpora | Optional `/var/lib/honmono/corpora` for active Proof of Compute (without it, PoC applies the `0.25` floor uniformly) |
| Hugging Face | `honmonolabo/monodetector` read-only (baked in; only owner/publisher hosts set `HONMONO_DT_HF_TOKEN`) |

> **Security & Upgrade Notice (`1.5.0-dt`):** Never copy holdout pages, holdout secrets, or owner bootstrap tokens onto miner hosts. Mechanism `1.5.0-dt` binds `mechanism` inside the whole-receipt canonical SHA-256 signature (`honmono:receipt:v3:`) and enforces signed peer receipts on live chains.

## Steps to Start Validating (Docker — Recommended)

### Step 1 — Register, stake, and confirm your validator UID

```bash
btcli wallet new_coldkey --wallet.name validator
btcli wallet new_hotkey  --wallet.name validator --wallet.hotkey default
btcli subnet register --netuid 140 --subtensor.network finney \
  --wallet.name validator --wallet.hotkey default
btcli stake add --wallet.name validator --wallet.hotkey default --netuid 140
btcli subnet metagraph --netuid 140 --subtensor.network finney
```

Confirm your UID shows `VPERMIT = *` (`true`). You can also view all validator UIDs on `https://taostats.io/subnets/140/metagraph` or in the Honmono Admin Panel (`https://honmono.io/admin`).

### Step 2 — Prepare host directories & private holdout

Place ≥256 sealed pages (1,000+ pages recommended for disjoint scoring + gate rotation, 512×512) per lane under `/var/lib/honmono/holdout` (with optional forged-region masks in `masks/`), and keep your **hotkey-only wallet folder OUTSIDE `/var/lib/honmono`** at `/opt/honmono-validator/wallets` so the `/wallets:ro` mount stays genuinely read-only:

```text
/var/lib/honmono/                          # read-write state & holdout
├── holdout/{scan,photo,digital}/{authentic,forged,masks}
├── corpora/                               # optional PoC corpora
└── state/

/opt/honmono-validator/                    # read-only secrets & hotkey ONLY
├── .env                                   # chmod 600
└── wallets/validator/hotkeys/default      # NEVER copy coldkeys here
```

```bash
sudo mkdir -p /var/lib/honmono/{holdout,corpora,state} /opt/honmono-validator/wallets
sudo chown -R 10001:10001 /var/lib/honmono /opt/honmono-validator/wallets
```

### Step 3 — Create `/opt/honmono-validator/.env`

All mainnet defaults (`netuid=140`, `finney`, `api.honmono.io`, `honmonolabo/monodetector`, quorum `2`) are already baked into `bateesa/validatot:latest`. Only set your secrets (and wallet name if not `validator`/`default`):

```bash
sudo mkdir -p /opt/honmono-validator
sudo tee /opt/honmono-validator/.env >/dev/null <<EOF
HONMONO_VALIDATOR_TOKEN=<your-validator-token>
HONMONO_DT_HOLDOUT_SECRET=$(openssl rand -hex 32)
# Optional overrides:
# HONMONO_WALLET_NAME=validator
# HONMONO_WALLET_HOTKEY=default
# HONMONO_NETUID=737            # uncomment for testnet
# HONMONO_NETWORK=test          # uncomment for testnet
EOF
sudo chmod 600 /opt/honmono-validator/.env
```

### Step 4 — Verify readiness (`dt doctor --live`)

```bash
docker run --rm \
  --read-only --cap-drop=ALL --security-opt=no-new-privileges:true \
  --shm-size=2g --tmpfs /tmp:rw,noexec,nosuid,size=2g \
  --env-file /opt/honmono-validator/.env \
  -v /var/lib/honmono:/var/lib/honmono \
  -v /opt/honmono-validator/wallets:/wallets:ro \
  bateesa/validatot:latest dt doctor --live
```

Confirm `"hard_fail": false` and `"ok": true`.

### Step 5 — Start the validator

**Option A — One-line script (recommended):**
```bash
# CPU host:
./scripts/run_validator.sh

# NVIDIA GPU host:
./scripts/run_validator.sh --gpu

# Other commands:
./scripts/run_validator.sh doctor     # run dt doctor --live inside the image
./scripts/run_validator.sh status     # show container status
./scripts/run_validator.sh logs       # follow container logs
./scripts/run_validator.sh stop       # stop container
./scripts/run_validator.sh pull       # pull latest image
```

Or via the `honmono` CLI wrapper:
```bash
honmono validator doctor
honmono validator run                 # add --gpu for NVIDIA CUDA hosts
honmono validator logs
```

**Option B — Direct `docker run`:**
```bash
# CPU host:
docker run -d --name honmono-validator --restart unless-stopped \
  --read-only --cap-drop=ALL --security-opt=no-new-privileges:true \
  --shm-size=2g --tmpfs /tmp:rw,noexec,nosuid,size=2g \
  -p 127.0.0.1:9108:9108 \
  --env-file /opt/honmono-validator/.env \
  -v /var/lib/honmono:/var/lib/honmono \
  -v /opt/honmono-validator/wallets:/wallets:ro \
  bateesa/validatot:latest

# NVIDIA GPU host (add --gpus all, -e HONMONO_DT_DEVICE=cuda, and :gpu):
docker run -d --gpus all --name honmono-validator --restart unless-stopped \
  --read-only --cap-drop=ALL --security-opt=no-new-privileges:true \
  --shm-size=2g --tmpfs /tmp:rw,noexec,nosuid,size=2g \
  -p 127.0.0.1:9108:9108 \
  --env-file /opt/honmono-validator/.env \
  -e HONMONO_DT_DEVICE=cuda \
  -v /var/lib/honmono:/var/lib/honmono \
  -v /opt/honmono-validator/wallets:/wallets:ro \
  bateesa/validatot:gpu
```

**Option C — Docker Compose** (from repo root with `.env`):
```bash
docker compose -f docker/docker-compose.validator.yml up -d
# GPU:
docker compose -f docker/docker-compose.validator.yml --profile gpu up -d validator-gpu
```

> **Do not** run three separate single-lane validator containers on one wallet — they collide on Bittensor's 100-block `set_weights` rate limit. Always run one `honmono-validator` container.

## Window Execution (Blocks 300–359)

1. Sync `θ_t` from on-chain `dg2` (or `GET /v1/dt/globals` under Option 1) and rotate your private holdout + separate gate split for that round.
2. Pull in-window `dt2`/`dt1` commits (`commit_block ≥ put_start`, `window == widx`), verify sizes/revision/digest/hotkey, and drop blocked, copied, or spoofed updates.
3. Score **once** per window (`L(θ) − L(θ + β·Δ) + 0.5·ΔMCC + 0.25·Δmask`, soft 512 px PoC); cache pending state while awaiting peers.
4. Relay signed receipts via `api.honmono.io` (deduplicated per `merge_digest`), reconcile stake-majority updates + median rounded scores, and merge top 10.
5. Pass gate (`ΔMCC ≥ −0.05`) + smoke test; `honmono-api`'s Option 1 publisher (or owner validator) uploads `θ_{t+1}` once quorum agrees.
6. Submit combined weights **once** after all 3 lanes finalize (1/3 per published lane; unpublished thirds burned) and report to `api.honmono.io`.
