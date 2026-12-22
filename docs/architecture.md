# Honmono architecture

Honmono has **two loops** that share one detector family.

1. **Distributed training (product)** — shared θ per lane; miners put weight updates; validators score/merge; emissions ∝ contribution (mechanism **1.3.0**).  
2. **Customer tasks** — console / API jobs scored by Honmono workers using the **serving global** for that lane.

The DT loop lives in this repository. The customer loop lives in sibling [`honmono-api`](https://github.com/Honmono-ai/honmono-api) (FastAPI + Postgres + Redis + workers) and [`honmono-site`](https://github.com/Honmono-ai/honmono-site).

**Networks:** testnet netuid **737**, mainnet **140** — [networks.md](networks.md).  

> **HARD CAPS:** One Δ per hotkey per lane per put window · top 10 paid · architecture is fixed — not multi-model.  
> → [miner_caps.md](miner_caps.md) · [distributed_training.md](distributed_training.md)

**Canonical HF object store (public):** [`honmonolabo/monodetector`](https://huggingface.co/honmonolabo/monodetector)  
Layout: `dt/global/{lane}/r{N}/` (`model.safetensors`, `global.json`, `digest`).

![Honmono architecture](honmono-architecture.jpg)

Word pack with diagrams (DT loops, miner/validator, rewards, anti-gaming, customer serve, netuids **737** / **140**): [`Honmono_Subnet_Architecture.docx`](Honmono_Subnet_Architecture.docx). Regenerate with `python scripts/build_architecture_docx.py`.

## Big picture

```mermaid
flowchart TB
  subgraph dt [Distributed training loop]
    Chain[Bittensor chain]
    HF[HF honmonolabo/monodetector]
    Miners[Miners]
    Val[Validators]
    Holdout[Sealed holdout]
    Miners -->|sync θ_t| HF
    Miners -->|put Δ + dt1| Chain
    Miners -->|upload updates| HF
    Val -->|score Δ| Holdout
    Val -->|merge top 10 → θ_t+1 + dg1| Chain
    Val -->|publish global| HF
  end

  Serving[Serving global per lane]

  subgraph customer [Customer task loop]
    Users[Console and API clients]
    API[Honmono API]
    Bucket[Object bucket R2]
    DB[(Job database)]
    Workers[Serving workers]
    Users -->|upload page or batch| API
    API -->|store bytes| Bucket
    API -->|enqueue job| DB
    Workers -->|claim job| DB
    Workers -->|materialize θ| Serving
    Workers -->|write score| DB
    API -->|History result| Users
  end

  HF -->|θ for lane| Serving
  Val -->|DT round report / serve-global| API
```

### The bridge

Training and customer traffic meet at **one published global θ per lane**:

1. Validators merge useful miner updates → publish θ_{t+1} on HF (+ `dg1` on chain).  
2. Serving workers materialize that checkpoint (`hf://honmonolabo/monodetector@…/dt/global/{lane}/rN`).  
3. User uploads never enter the training holdout.

---

## Rewards (DT)

Paid from **miner emissions** on the subnet.

| Rule | Value |
|---|---|
| Lanes | `scan` / `photo` / `digital` — each lane scored separately |
| How many paid | **Top 10** positive Gauntlet scores per window (`HONMONO_DT_PAID_TOP`) |
| Shape of pay | Power-normalized positive LossScore (+ OpenSkill-lite ordinal when present) |
| Architecture | **Fixed** Honmono backbone — no custom `model.py` |
| Updates | **One Δ (or full θ) per hotkey per lane per put window** |
| Anti-Sybil | One paying hotkey per coldkey |
| Anti-copy | Near-identical Δ digests dropped |

---

## What each part does

| Piece | Role |
|---|---|
| **Console / clients** | Users upload one page or a batch, optional template, pick a lane. |
| **Honmono API** | Auth, uploads, Redis Streams queue, History, leaderboard, serving policy, DT round ingest, and the miner eligibility gate. |
| **Object bucket** | Cloudflare R2 for customer page bytes. |
| **Serving workers** | Claim jobs, run the **serving global** for the lane, write `p_fake`. |
| **Miners** | Sync θ from HF, train a shard, put **one** weight update + `dt1` per lane/window. |
| **Validators** | Score Δ on sealed holdout, keep admin-allowed miners, merge top 10, publish θ, `set_weights`, push round reports. |
| **Bittensor chain** | Metagraph, `dt1` / `dg1` commitments, weights / emissions. |
| **Hugging Face** | Canonical shared θ + miner updates: [`honmonolabo/monodetector`](https://huggingface.co/honmonolabo/monodetector). |

---

## Loop 1 — Distributed training (subnet truth)

### Purpose
Improve one shared detector per lane; pay miners whose updates help on a private holdout.

### Sequence
1. Owner / ops publishes θ₀ (bootstrap) on HF.  
2. Miners sync θ_t, train locally during the **put** window, put Δ + `dt1`.  
3. Validators score on sealed holdout; drop non-positive / bad sync / copies.  
4. Top 10 positive scores merge → θ_{t+1}; publish on HF + `dg1`.  
5. Chain weights ∝ contribution; API serving policy points at the new global.

Details: [flow.md](flow.md) · [distributed_training.md](distributed_training.md).

### Miner specialization (lanes)

| Lane | Strength |
|---|---|
| `scan` | Flat scans, statements, photocopies |
| `photo` | Phone shots, ID cards |
| `digital` | PDFs and born-digital pages |

Digital training uses `commercial/digital`, RealText-V2, Doc-Protocol RTM and OSTF, or AIForge when those corpora are mounted under `HONMONO_DATA_ROOT`. A full RealText-V2 pull is large. `honmono dt datasets-pull --smoke --names realtext_v2` mounts forged `part000` pages and masks plus pristine `part002` pages, which is enough for the digital miner to train. Scan and photo can train on FantasyID. Each lane keeps its own published `θ`.

---

## Loop 2 — Customer tasks

### Purpose
Many users send pages; each is scored by a Honmono worker using the serving global for that lane.

### Sequence
1. User submits from console or `POST /v1/detect` / batch.  
2. API stores bytes in R2, enqueues a job on Redis Streams.  
3. A worker claims the job, materializes the lane’s serving package / HF global, scores.  
4. Job → `scored`; History and clients read `p_fake`.

User tasks **never** wait on the next put/sync window. Scale with more workers.

### Speed (target)

| Stage | Order |
|---|---|
| Accept + store | ~1–3 s |
| Detect one page (warm worker) | ~1–3 s typical |
| Queue wait when busy | seconds to minutes |

---

## Trust boundaries

| Boundary | Rule |
|---|---|
| Holdout | Owner/validator custody only — never published to miners |
| Updates | Shape/key checks, sync digest match, clip, Gauntlet filter |
| Customer bytes | Stay in bucket/API until a worker claims; miner training hosts do not see live jobs |
| Serving | Only materialize published global / configured `package_ref` |

---

## How the two loops connect

```text
DT window  →  θ_{t+1} on HF  →  serving workers (API)
                  ↑
            top-10 merged Δ
```

- **Emissions** follow DT contribution.  
- **User latency** follows the job queue and workers.  
- **Specialization** follows lanes.

---

## Related docs

- [flow.md](flow.md) — roles and window order  
- [miner_setup.md](miner_setup.md) — start mining  
- [validator_setup.md](validator_setup.md) — run a validator  
- [distributed_training.md](distributed_training.md) — mechanism detail  
- [mechanism.md](mechanism.md) — scoring numbers  
- [networks.md](networks.md) — netuids  
