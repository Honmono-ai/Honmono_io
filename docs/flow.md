# How a DT window works

Product mechanism **1.3.0**: shared global θ per lane, miners put weight updates, validators score and merge. (Legacy exam package contests are retired.)

> **HARD CAPS:** One Δ per hotkey per lane per put window · top 10 paid · architecture is fixed — not multi-model.  
> → [miner_caps.md](miner_caps.md)

Networks: testnet **737**, mainnet **140** — [networks.md](networks.md).

## The three roles

| Role | Does | Does not |
|---|---|---|
| **Miner** | Sync θ_t, train shard, put **one Δ per lane per window**, commit `dt1` | Ship arbitrary `model.py`, host customer APIs |
| **Validator** | Score updates on sealed holdout, keep only admin-allowed miners, Gauntlet top-k pay, merge θ | Trust miner-reported scores |
| **Ops / API** | Serving policy, miner eligibility, round ingest | Train miners |

## Miner, in order

1. Register on the subnet (`HONMONO_NETUID` = 737 or 140).
2. In the first 60 blocks of the 360-block window, pull the latest global and update local weights.
3. During the **put** phase (blocks 60–239): train once → write update → commit `dt1` once (digest + repo).
4. During the submit phase (blocks 240–299): upload the committed bytes to your repo once (reveal).
5. After the score phase: rebase onto θ_{t+1} if published.
6. Repeat. At most **one update per hotkey per lane per put window**.

Details: [miner_setup.md](miner_setup.md) · [distributed_training.md](distributed_training.md).

## Validator, in order

1. Wait through miner update, put, and submit. Score only in blocks 300–359 of the 360-block window.
2. Snapshot metagraph, collect in-time updates, and drop miners the admin has not allowed.
3. Score Δ on holdout; drop non-positive / failed sync checks.
4. Pay and merge top-k (`HONMONO_DT_PAID_TOP`, default 10).
5. Publish global + aggregate report; `POST /v1/admin/dt/round` so ops sees registered miners / rewards.

Details: [validator_setup.md](validator_setup.md) · [telemetry.md](telemetry.md).

## Serving

Customer traffic never hits the holdout. Workers load the serving global from API policy, typically materialized from public HF [`honmonolabo/monodetector`](https://huggingface.co/honmonolabo/monodetector):

```bash
export HONMONO_DT_HF_REPO=honmonolabo/monodetector
honmono dt serve-global --global …/rN --lane scan --out serving.json \
  --materialize ./serving-pkg --hf-repo honmonolabo/monodetector
# API serving policy is updated from the published global
```
