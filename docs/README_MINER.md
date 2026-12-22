<p align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../assets/logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="../assets/logo.svg" />
    <img src="../assets/logo.png" alt="Honmono" width="64" />
  </picture>
</p>

# Honmono Miner Guide

Train Honmono's shared `doc_forensic` detector (`convnext_atto`) on `scan`, `photo`, and `digital` lanes and earn emissions for improving holdout accuracy.

- **Mainnet:** netuid **140** (`finney`) · **Testnet:** netuid **737** (`test`)
- **Published weights (read-only):** [honmonolabo/monodetector](https://huggingface.co/honmonolabo/monodetector)

## Benefits & Advantages

- **Fair Day-1 payouts:** New miners start at full participation (`binary_ma = 1.0`) and earn directly from each window's contribution score (top 10 paid, ties split evenly — no 4-week wait).
- **Earn across all 3 lanes with one hotkey:** Multi-lane `dt2` packs `scan`, `photo`, and `digital` into one on-chain commitment slot. Each published lane pays 1/3 of validator weight — improving more lanes multiplies your payout.
- **No custom model engineering:** Fixed 3.7M-parameter `doc_forensic` architecture. Focus purely on data quality and training.
- **Low hardware barrier:** Runs on CPU (~16 GB RAM); GPU (`HONMONO_DT_DEVICE=cuda`) is optional.
- **Protected work:** Commit–reveal stops committing 4 blocks before the deadline and snapshots exact committed files for reveal; pairwise (`≥0.90`) and subspace (`≥0.965`) anti-copy plus stalled-round checks (excluding your own updates) block copiers.
- **Commercial-ready data path:** Built-in commercial loader (`commercial/{lane}`) and seeded CC0 generator keep mainnet training compliant and distinct across miners.

## Requirements

| Item | Requirement |
|---|---|
| Machine | Python 3.10+, 16 GB RAM, disk for corpora (GPU optional) |
| Registration | **1 TAO** — register your hotkey on netuid **140** (`finney`) (or **737** testnet) |
| Training dataset access | **1 TAO** sent to `5Ft46GzDDo9NdPXxpE4sA4CWRpbQ3wtpxH6E2RQkYdgF7YQV` — **pay from the coldkey that owns your miner hotkey** so we can match your payment |
| Approval | Admin allowlist approval before receiving payouts |
| Hugging Face | Your own model repo (`HONMONO_DT_MINER_HF_REPO`, **≤46 chars** to fit 3-lane 128-byte `dt2`) + write token (`HONMONO_DT_MINER_HF_TOKEN`) |
| Data | Real pages under `HONMONO_DATA_ROOT` (`HONMONO_DT_COMMERCIAL_ONLY=1` on mainnet) |

> **Program notice:** We're starting with distributed training of forged-document detector models. Training specs, scoring, and dates will be posted in **`#announcements`**.
>
> **Rules:** 1 update per hotkey per lane per window · 1 paying hotkey per coldkey (best score wins) · top 10 positive scores paid & merged · never write to `honmonolabo/monodetector`.

## Steps to Start Mining

### Step 1 — Install & select network

```bash
git clone https://github.com/Honmono-ai/Honmono_io && cd Honmono_io
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e '.[chain,torch]'
cp .env.example .env
./scripts/set_network.sh main    # or: ./scripts/set_network.sh test
```

### Step 2 — Create wallet, pay for training dataset access, and register on netuid 140

1. Create your coldkey and hotkey (or use your existing wallet):
```bash
btcli wallet new_coldkey --wallet.name miner
btcli wallet new_hotkey  --wallet.name miner --wallet.hotkey default
```

2. **Pay 1 TAO for training dataset access** — **pay from the exact coldkey that owns your miner hotkey** so we can match your payment:
```bash
btcli wallet transfer \
  --wallet miner \
  --dest 5Ft46GzDDo9NdPXxpE4sA4CWRpbQ3wtpxH6E2RQkYdgF7YQV \
  --amount 1 \
  --network finney
```

3. **Register on mainnet netuid 140 (1 TAO):**
```bash
btcli subnet register \
  --netuid 140 \
  --wallet miner \
  --wallet-hotkey default \
  --network finney
```

Check your assigned UID:
```bash
btcli subnet metagraph --netuid 140 --network finney
```

### Step 3 — Configure `.env`

Create your own Hugging Face model repo (e.g. `your-org/honmono-updates`) and write token, then set:

```bash
HONMONO_WALLET_NAME=miner
HONMONO_WALLET_HOTKEY=default
HONMONO_DT_HF_REPO=honmonolabo/monodetector
HONMONO_API_URL=https://api.honmono.io
HONMONO_DT_MINER_HF_REPO=your-org/honmono-updates
HONMONO_DT_MINER_HF_TOKEN=hf_...
HONMONO_DATA_ROOT=/path/to/honmono-corpora
HONMONO_DT_REQUIRE_REAL_DATA=1
HONMONO_DT_ALLOW_SYNTHETIC=0
```

### Step 4 — Mount training data

Always load `.env` into your shell first (`set -a; source .env; set +a`) and pass a **unique random `--seed`** so your generated pages do not duplicate another miner's pages (F6):

```bash
set -a && source .env && set +a

# Mainnet (commercially cleared data + unique per-miner seed + official dataset access):
MINER_SEED=$(python3 -c 'import secrets; print(secrets.randbelow(10**9))')
python scripts/generate_commercial_corpora.py --root "$HONMONO_DATA_ROOT" --per-class 64 --seed "$MINER_SEED"
# Place your training dataset / official Idiap Zenodo FantasyID open split under "$HONMONO_DATA_ROOT"

# Testnet / research only (optional non-commercial packs):
# honmono dt datasets-pull --allow-noncommercial --smoke --names realtext_v2

# Verify every lane has samples > 0:
honmono dt datasets --lane scan
honmono dt datasets --lane photo
honmono dt datasets --lane digital
```

### Step 5 — Verify readiness

```bash
honmono dt doctor --miner --live
```

Miners do **not** need a validator API token; `dt doctor --miner --live` checks your HF repo + `HONMONO_DT_MINER_HF_TOKEN`, data root, chain reachability, and public allowlist approval status (`GET /v1/dt/allowlist/status`).

### Step 6 — Start the miner

```bash
# Train all 3 lanes in one process (recommended):
honmono dt miner-live --root ./dt-store --lane all

# Or run a single lane:
honmono dt miner-live --root ./dt-store --lane scan
```

## Window Schedule (360 blocks · ~72 min)

| Blocks | Phase | What `miner-live` does |
|---|---|---|
| `0–59` | Update | Pulls latest `dg2` / `GET /v1/dt/globals` pinned `θ` and rebases |
| `60–239` | Put | Trains at 512 px and commits combined `dt2` at quota-safe intervals |
| `240–299` | Reveal | Uploads `model.safetensors` + `manifest.json` to your HF repo |
| `300–359` | Score | Validators score, merge top 10, and set weights |

## Quick Troubleshooting

- `missing_global` → verify `HONMONO_DT_HF_REPO=honmonolabo/monodetector` and on-chain `dg2`.
- `no_training_data` → verify `HONMONO_DATA_ROOT` and `honmono dt datasets --lane <lane>`.
- Scored but unpaid → confirm admin allowlist approval, positive score (no MCC drop), and top-10 rank.
