# Mechanism

**Product path = distributed training of one shared detector per lane** (mechanism **1.3.0**).

Legacy exam package contests have been **removed** from the codebase. Miners train from a shared global checkpoint θ_t, submit weight updates Δ, and earn when those updates improve a private holdout. Customers always run the merged global θ_{t+1}.

> **HARD CAPS (read this):**  
> **One Δ per hotkey per lane per put window · top 10 paid · architecture is fixed — not multi-model.**  
> Full table: [miner_caps.md](miner_caps.md).

```text
θ_t (HF) → miners train → Δ + dt1 commit → validators Gauntlet-score
         → merge top 10 Δ → θ_{t+1} + dg1 → set_weights → API serves θ_{t+1}
```

Details: [distributed_training.md](distributed_training.md). Mentors: [mentor_revision.md](mentor_revision.md).  
Networks: testnet **737**, mainnet **140** — [networks.md](networks.md).

| Role | How they earn / what they do |
|---|---|
| **Miner** | Always rebase onto latest θ; **one** put-window Δ per lane; `dt1`; only **top 10** paid + merged |
| **Validator** | Score Δ, merge top 10 into θ, publish global, `set_weights`; earn via consensus |
| **Customer** | honmono-api serving lane → `hf://honmonolabo/monodetector@…/dt/global/{lane}/rN` (materialized package) |

**Who is paid:** at most **10** miners per window (`HONMONO_DT_PAID_TOP`).  
**When:** each 360-block window (~72 minutes), after miners update, train, and submit.  
**Architecture:** Honmono canonical only — miners do **not** ship alternate models.  
**Score:** LossScore `L(θ) − L(θ + β·Δ)` blended with MCC Δ; MCC regression zeros payout.  
**Consensus:** `HONMONO_DT_MERGE_QUORUM` default **2** (solo offline: set `1`).
