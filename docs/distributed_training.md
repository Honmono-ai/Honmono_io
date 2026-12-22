# Distributed training mechanism

**This is the product mechanism** (on-chain `MECHANISM_VERSION` **1.3.0**).
Honmono runs **registered distributed training of one shared detector per
lane**. Miners host their own updates, commit `dt1` before the put deadline, and upload the bytes after it. Clients serve a single **global checkpoint** built by merging useful
miner weight updates. Exam-style package contests are **not** the incentive or
serving path (`HONMONO_TRAINING_MODE=distributed` by default).

> **HARD CAPS:** One Δ per hotkey per lane per put window · **top 10** paid ·  
> architecture is **fixed** — **not multi-model**.  
> Anti-Sybil: one hotkey/coldkey · anti-copy: near-identical Δ dropped.  
> → [miner_caps.md](miner_caps.md)

Gap / polish map: [dt_world_class_gap_analysis.md](dt_world_class_gap_analysis.md).

Tag: **1.3.0-dt**. Legacy exam contest code has been **deleted**.

## What we took from other subnets

| Source | Idea we reuse | What we do not copy blindly |
|---|---|---|
| **Templar / Gauntlet** | Score each pseudo-gradient by holdout loss improvement; pay only positive contributors; sync checks; power-normalized weights | LLM-scale DeMo compression, OpenSkill (later), unique-data PoC (later) |
| **Macrocosmos FL (SN9)** | Periodic aggregation of miner updates beats single-miner training | Data-center all-reduce assumptions |
| **DSTRBTD** | All-reduce / bandwidth incentives | Unstable for small document models; start with validator-side merge |
| **FL literature** | FedAvg is poisonable → use **score filter + norm clip + trimmed / weighted mean** | Full secure aggregation (phase 4+) |

Core formula (Templar-style), for update Δ on holdout batch D:

```text
Score(Δ) = L(θ, D) − L(θ + β·Δ, D)
```

Positive score ⇒ candidate. Negative / zero ⇒ ignored.  
Each window, only the **top 10** positive Gauntlet scores are **paid and merged** into θ
(`HONMONO_DT_PAID_TOP`, default 10); their shares are power-normalized to 1.

### Miner capacity (HARD CAPS — not multi-model)

| Cap | Honmono DT (mentor / Gauntlet-style) |
|---|---|
| **Architecture** | **Fixed** — 1 canonical arch (no custom `model.py`) |
| **Updates** | **1 Δ (or full θ) per hotkey per lane per put window** (overwrite if re-put) |
| **Lanes** | Up to 3 (`scan`, `photo`, `digital`) — still one update **each** per window |
| **Paid / merged** | **Top 10** positive scores only (`HONMONO_DT_PAID_TOP`) |

See [miner_caps.md](miner_caps.md). Networks: testnet **737**, mainnet **140** — [networks.md](networks.md).

## Target loop

```text
1. Owner publishes global checkpoint θ_t (canonical architecture, safetensors)
2. Miners train locally from θ_t → submit update Δ_i = θ_i − θ_t (or full θ_i)
3. Validators score Δ_i on a private rotating holdout
4. Aggregate top / positive Δ → θ_{t+1} = θ_t − α · Aggregate(Δ)
5. Serving workers load only θ_{t+1}
6. Chain weights ∝ contribution scores (power-normalized)
```

## GPU or not?

| Role | Need GPU? |
|---|---|
| **Miner training (starter / small CNN, ~width 32)** | **No** — CPU works; GPU optional and faster |
| **Miner training (ViT-base / larger)** | **Recommended** — CPU is possible but slow |
| **Validator scoring of updates** | **No** for starter-scale; CPU is the default for consensus |
| **Customer serving** | **No** — same CPU float32 path as today |

Build and CI are **CPU-first**. Miners may set `HONMONO_DT_DEVICE=cuda` when available.

## Canonical architecture

Production default is **`doc_forensic`** (timm ConvNeXt-atto, ImageNet-pretrained
when `HONMONO_DT_DOC_PRETRAINED=1`). CI may pin `starter`. The architecture is
fixed and owned by Honmono. Miners may **not** ship arbitrary `model.py` — only
weight updates against the published global.

## Update format

```text
update/
  manifest.json     # hotkey, lane, round, global_digest, kind=delta|full
  model.safetensors # state dict (delta tensors or full weights)
```

- `kind=delta`: tensors are `θ_local − θ_global` (same keys as global).
- Max update size: same lane cap as packages (512 MiB).
- Only `.safetensors` + `manifest.json`.

## Aggregation (v1)

1. Drop updates with `Score ≤ 0`, non-finite tensors, or failed shape/key checks.
2. Skip integer BatchNorm counters in every L2 / clip.
3. Clip each Δ by L2 norm (`DT_CLIP_NORM`) after median-relative scale.
4. Drop only the low-weight tail, then take a score-weighted average of the rest.
5. `θ_{t+1} = θ_t + Aggregate(Δ)` (deltas are local−global, so add).
6. Skip the merge when nobody is paid or the allowlist is locked.

## Holdout

Owner-held, never published to miners. Rotating between rounds. Used only to
score contributions — **not** the old multi-day sealed exam competition.

## Cutover flags

| Env | Meaning |
|---|---|
| `HONMONO_DT_DEVICE=cpu\|cuda` | Train device for local miner steps |
| `HONMONO_DT_PAID_TOP` | Max miners paid+merged per window (default **10**) |

## CLI (offline)

```bash
honmono dt init-global --lane scan --out global/
honmono dt train-local --lane scan --global global/ --sources data/ --out update/ --epochs 2
honmono dt score --lane scan --global global/ --updates updates/ --holdout holdout/ --out scores.json
honmono dt aggregate --global global/ --updates updates/ --scores scores.json --out global-next/
honmono dt round --lane scan --global global/ --miners miners/ --holdout holdout/ --out global-next/
```

## Miner / validator window loops

Offline production-shaped loops live in `honmono/dt/miner_loop.py` and
`validator_loop.py`, backed by a local `FileStore` (stand-in for R2/HF):

```text
every tick → miner/validator pull latest θ (HF + dg1 round) so nobody is left behind
put phase  → miner rebases on θ_t, trains UID shard, puts Δ, emits dt1 string
sync phase → validator scores Δ, gauntlet payout shares, aggregates,
             regression-gates MCC, publishes θ_{t+1} + dg1, set_weights callback
```

Miners **must** train from the current published global. Updates whose
`global_digest` does not match θ_t fail the sync gate and are dropped. Live
`miner_tick` refreshes θ even outside the put window so the next train starts
on θ_{t+1}, not a stale local checkpoint.

```bash
# Multi-window FileStore simulation (no chain)
honmono dt simulate --lane scan --root /tmp/dt-store --windows 5 --miners 2

honmono dt miner-window --root /tmp/dt-store --lane scan --hotkey m1 --uid 1 --block 0
honmono dt validator-window --root /tmp/dt-store --lane scan --block 10 --peers peers.json
honmono dt publish-global --root /tmp/dt-store --lane scan
honmono dt serve-global --global /tmp/dt-store/scan/global/round_3 --lane scan --out manifest.json
```

`serving_bridge` builds a honmono-api manifest with `mode=distributed`.
When `HONMONO_DT_HF_REPO` is set, `package_ref` is
`hf://{repo}@{rev}/dt/global/{lane}/r{N}`; otherwise `global://{lane}/{digest}`.
`honmono dt serve-global --materialize DIR` writes an Engine-ready package tree.
Serving cutover is gated by `HONMONO_TRAINING_MODE=distributed`.

## Hugging Face object store

Canonical public remote for shared θ + miner updates:

**[`honmonolabo/monodetector`](https://huggingface.co/honmonolabo/monodetector)**  
Paths: `dt/global/{lane}/r{N}/` (`model.safetensors`, `global.json`, `digest`).

```bash
export HONMONO_DT_HF_REPO=honmonolabo/monodetector
export HF_TOKEN=…   # or HONMONO_DT_HF_TOKEN (write needed to publish θ)

honmono dt hf-push-global --root /tmp/dt-store --lane scan
honmono dt hf-pull-global --root /tmp/dt-store --lane scan
honmono dt hf-pull-updates --root /tmp/dt-store --lane scan --round 3

# Serving manifest that points API at HF
honmono dt serve-global --global …/r3 --lane scan --out manifest.json \
  --materialize ./serving-pkg --hf-repo honmonolabo/monodetector
```

Miner/validator windows auto-mirror to HF when the env repo is set
(local `FileStore` stays the working cache). Aggregation clips each update's L2
norm (`HONMONO_DT_CLIP_NORM`), merges the agreed top-K paid updates without
dropping paid contributors, and writes a signed `merge_digest` receipt
(including `params_digest`) so validators converge on consensus.

## Live (product)

```bash
# Validators launch the hardened compiled Docker image:
honmono validator run
# Or with NVIDIA GPU:
honmono validator run --gpu

# Miners run directly from source:
honmono dt miner-live --root ./dt-store --lane all    # --uid optional (resolved from metagraph)
```

## Phases

0. Offline DT + windows + Gauntlet + FileStore — **done**.  
1. HF object store + trimmed-mean + merge receipts + API resolve — **done**.  
2. **Cutover: distributed default** — **done**.  
3. **Delete legacy exam modules** — **done**.  
4. Live HF repo on testnet **737** / mainnet **140** — **`honmonolabo/monodetector` public** (θ₀ bootstrapped); dashboards + dual validators remain ops polish.  

Ops: `HONMONO_DT_HF_REPO=honmonolabo/monodetector` → `honmono dt hf-bootstrap` (owner); validators use `HONMONO_DT_HOLDOUT_*`; `HONMONO_DT_MERGE_QUORUM≥2` with ≥2 validators; miners omit `--uid` (metagraph resolve).
