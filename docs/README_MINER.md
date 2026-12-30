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
| Data | **All required full-size datasets for your chosen lane** (`HONMONO_DT_COMMERCIAL_ONLY=0` default, `HONMONO_DT_REQUIRE_ALL_LANE_DATASETS=1`). Do **not** use `--smoke`. |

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

Create your own Hugging Face model repo (e.g. `your-org/honmono-updates`) and write token, accept the instant auto-gated license on [`Scam-AI/AIForge-Doc-v1`](https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v1) and [`Scam-AI/AIForge-Doc-v2`](https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v2), then set:

```bash
HONMONO_WALLET_NAME=miner
HONMONO_WALLET_HOTKEY=default
HONMONO_DT_HF_REPO=honmonolabo/monodetector
HONMONO_API_URL=https://api.honmono.io
HONMONO_DT_MINER_HF_REPO=your-org/honmono-updates
HONMONO_DT_MINER_HF_TOKEN=hf_...
HF_TOKEN=hf_...                               # needed to pull auto-gated AIForge-Doc-v1/v2
HONMONO_DATA_ROOT=/path/to/honmono-corpora
HONMONO_DT_COMMERCIAL_ONLY=0                  # default: all lane datasets active
HONMONO_DT_REQUIRE_ALL_LANE_DATASETS=1        # default: all required lane datasets enforced
HONMONO_DT_REQUIRE_REAL_DATA=1
HONMONO_DT_ALLOW_SYNTHETIC=0
```

### Step 4 — Download & verify ALL required datasets for your lane(s)

> **Mandatory full-lane rule:** Every miner MUST mount and train at full capacity on **all required full-size datasets** for their chosen lane (do **not** use `--smoke`). Submissions missing datasets, using undersized/truncated folders, freezing the backbone, or running fewer than `20` steps are rejected **before model evaluation** (`0` evaluation, `0` reward).

| Lane | Required full-size datasets (verified minimums) |
|---|---|
| `scan` (**6**) | `commercial_scan` (≥100), `aiforge_doc` (≥5,000), `aiforge_doc_v2` (≥2,000), `t_sroie` (≥1,200), `rtm` (≥10,000), `tamperflow` (≥1,800) |
| `photo` (**4**) | `commercial_photo` (≥100), `tampered_ic13` (≥450), `rtm` (≥10,000), `realtext_v2` (≥10,000) |
| `digital` (**5**) | `commercial_digital` (≥100), `realtext_v2` (≥10,000), `rtm` (≥10,000), `ostf` (≥500), `aiforge_doc` (≥5,000) |

Always load `.env` into your shell first (`set -a; source .env; set +a`) and pass a **unique random `--seed`** for your generated commercial pack so your pages do not duplicate another miner's pages:

```bash
set -a && source .env && set +a

# 1. Generate local commercial baseline packs (scan, photo, digital) with a unique seed
MINER_SEED=$(python3 -c 'import secrets; print(secrets.randbelow(10**9))')
python scripts/generate_commercial_corpora.py --root "$HONMONO_DATA_ROOT" --per-class 64 --seed "$MINER_SEED"

# 2. Download ALL required Hugging Face corpora (full splits — do NOT pass --smoke)
honmono dt datasets-pull --include-large

# 3. Verify every lane meets 100% dataset coverage and full-size minimums
honmono dt datasets --lane scan
honmono dt datasets --lane photo
honmono dt datasets --lane digital
```

Training batches are automatically **50/50 class-balanced (authentic / forged)** with native `512×512` genuine crops mixed into training across all datasets in the lane, and windowed per put tick so full multi-dataset lanes stay fast and OOM-free. If upgrading from an older or interrupted download (including `--smoke`), re-run `honmono dt datasets-pull --include-large` — it resumes missing files and re-promotes clean `train/` and `test/` splits automatically.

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
- `missing_lane_datasets` / `blocked_incomplete_datasets` / `blocked_undersized_datasets` → run `honmono dt datasets-pull --include-large` (without `--smoke`) and `generate_commercial_corpora.py`, then check `honmono dt datasets --lane <lane>`.
- `blocked_low_capacity` → ensure full-model training (do not freeze backbone layers; ≥50% trainable layers updated, top-2 layer energy ≤85%, `train_steps >= 20`).
- `failed_poc` → ensure your update generalizes across your assigned shard and other shards on all lane datasets.
- Scored but unpaid → confirm admin allowlist approval, positive Harmonic-Mean score (no MCC drop, no False Alarm spike >3%, no Balanced Accuracy drop >1%), and top-10 rank.
