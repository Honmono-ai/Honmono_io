# Mining on Honmono (distributed training)

Start-to-finish mainnet guide: [README_MINER.md](README_MINER.md).

Product path is **DT** (mechanism `1.5.0-dt`): one shared detector per lane, miners submit **weight updates** via commit–reveal, not standalone multi-file packages. We're starting with distributed training of forged-document detector models — training specs, scoring, and dates are posted in **`#announcements`**.

> **HARD CAPS**  
> **One Δ per hotkey per lane per window · top 10 paid · architecture is fixed — not multi-model.**  
> Details: [miner_caps.md](miner_caps.md).

## Requirements checklist

| Need | Detail |
|---|---|
| Wallet + registration | **1 TAO** — coldkey/hotkey registered on netuid **140** (`finney`) or **737** (`test`) |
| Training dataset access | **1 TAO** sent to `5Ft46GzDDo9NdPXxpE4sA4CWRpbQ3wtpxH6E2RQkYdgF7YQV` from the **same coldkey** that owns your miner hotkey so we can match your payment |
| Network | Testnet **737** or mainnet **140** (`./scripts/set_network.sh`) |
| Software | Python ≥3.10, `pip install -e '.[chain,torch]'` |
| Global θ | Read-only sync from public HF [`honmonolabo/monodetector`](https://huggingface.co/honmonolabo/monodetector) |
| Miner repo | Host your revealed updates on **your** HF model repo: `HONMONO_DT_MINER_HF_REPO=<you>/<name>` + `HONMONO_DT_MINER_HF_TOKEN` |
| Commitments | Window-scoped multi-lane `dt2` (packs `scan`, `photo`, `digital` into 1 on-chain slot, binding `model.safetensors` + `manifest.json`) |
| Data | **All required full-size datasets for your chosen lane** (`HONMONO_DT_COMMERCIAL_ONLY=0` default, `HONMONO_DT_REQUIRE_ALL_LANE_DATASETS=1`). Pull via `honmono dt datasets-pull --include-large` + `generate_commercial_corpora.py` (do **not** use `--smoke`). |
| Eligibility | The admin must allow the hotkey before it can be paid |
| Hardware | CPU works for starter/`doc_forensic`; GPU optional (`HONMONO_DT_DEVICE=cuda`) |

## Networks

| | Netuid | `btcli` network |
|---|---|---|
| Testnet | **737** | `test` |
| Mainnet | **140** | `finney` |

```bash
./scripts/set_network.sh main   # or test
# 1) Training dataset access (1 TAO from the coldkey that owns your miner hotkey):
btcli wallet transfer --wallet <coldkey> \
  --dest 5Ft46GzDDo9NdPXxpE4sA4CWRpbQ3wtpxH6E2RQkYdgF7YQV --amount 1 --network finney
# 2) Register hotkey on netuid 140 (1 TAO):
btcli subnet register --netuid "$HONMONO_NETUID" --network "$HONMONO_NETWORK" \
  --wallet <coldkey> --wallet-hotkey <hotkey>
```

## Canonical HF repo & your miner repo

```bash
export HONMONO_DT_HF_REPO=honmonolabo/monodetector   # read-only
export HONMONO_DT_MINER_HF_REPO=your-org/honmono-updates
export HONMONO_DT_MINER_HF_TOKEN=hf_...              # write token for YOUR repo only
```

θ layout: `dt/global/{lane}/r{N}/model.safetensors` (+ `global.json`, `digest`).  
Example URI: `hf://honmonolabo/monodetector@<rev>/dt/global/scan/r0`

## How many models / updates? (HARD CAPS)

| Rule | Detail |
|---|---|
| Architecture | **Fixed.** One canonical `doc_forensic` backbone per lane. You do **not** upload custom `model.py`. |
| Per window | **One** update per hotkey per lane in each put phase (packed together in one `dt2` slot). |
| Lanes | You may train all three lanes (`scan`, `photo`, `digital`) — `dt2` commits all active lanes in one 128-byte slot. |
| Anti-Sybil | One paying hotkey per coldkey per lane (**best score wins**). |
| Payout | Only the top **10** positive Gauntlet scores merge and get paid (`HONMONO_DT_PAID_TOP`). |
| Not multi-model | You contribute to **one shared θ** — not N independent packages. |

See [miner_caps.md](miner_caps.md) · [distributed_training.md](distributed_training.md) · [networks.md](networks.md).

## Loop (short)

1. **Update (blocks 0–59):** download the published `θ_t` pinned by `dg2` on chain. Live miners never invent a local base model.
2. **Put (blocks 60–239):** train on your real shard (512 px, masks when present) and flush one combined multi-lane `dt2` commitment at a quota-safe interval (`HONMONO_DT_MIN_COMMIT_INTERVAL_BLOCKS=30` + final flush near the put deadline).
3. **Reveal (blocks 240–299):** upload the committed `model.safetensors` and `manifest.json` **once** to `HONMONO_DT_MINER_HF_REPO`.
4. **Score (blocks 300–359):** validators score, merge, and publish `θ_{t+1}` + `dg2`; rebase in the next update phase.

```bash
cp .env.example .env
./scripts/set_network.sh main    # or test
pip install -e '.[chain,torch]'
set -a && source .env && set +a
MINER_SEED=$(python3 -c 'import secrets; print(secrets.randbelow(10**9))')
python scripts/generate_commercial_corpora.py --root "$HONMONO_DATA_ROOT" --per-class 64 --seed "$MINER_SEED"
honmono dt datasets-pull --include-large
honmono dt datasets --lane scan
honmono dt doctor --miner --live
honmono dt miner-live --root ./dt-store --lane all
```

## Training & anti-gaming rules

- **All required lane datasets (full size):** Miners must mount and train on every required dataset for their lane (`scan`: 6, `photo`: 4, `digital`: 5). Missing datasets, `--smoke`/undersized folders, frozen-backbone / head-only updates, or `< 20` steps are rejected **before model evaluation** (`0` eval, `0` reward).
- **Balanced 50/50 training:** `miner-live` automatically balances every batch 50% authentic / 50% forged across all lane datasets and caps decoded items per tick to prevent OOM.
- **Harmonic-Mean holdout & per-dataset PoC:** Validators score each dataset slice independently (`Score = ΔLoss + 0.5·ΔMCC + 0.25·ΔMask`, zeroed on any MCC drop, False Alarm jump > 3%, or Balanced Accuracy drop > 1%) using Harmonic Mean across slices plus per-dataset Proof-of-Compute. Pairwise (`cosine ≥ 0.90`), subspace (`cosine ≥ 0.965`), and 5-round replay checks block copiers.

## Eligibility

Register on the target netuid. The admin must allow the hotkey before it can be paid.
