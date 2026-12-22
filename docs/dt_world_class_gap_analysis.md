# World-class distributed training — gap analysis

**Status:** Distributed training is the **product path** (`HONMONO_TRAINING_MODE=distributed`, mechanism **1.3.0**).  
Exam package contests are retired from pay/serving (legacy opt-in only). This document maps remaining polish (live HF repo, dashboards).

Audience: engineering + mechanism. Read with [distributed_training.md](distributed_training.md).

---

## 1. What “done” means for Honmono

Clients always run **one global detector** `θ_t` per lane. That checkpoint must **monotonically improve** (on a private holdout / production proxy) as miners contribute. Emissions pay **contribution quality**, not “who won an exam package contest.”

```text
θ_t  →  miners train  →  submit Δ  →  validators score Δ  →  merge  →  θ_{t+1}
                              ↓
                     chain weights / TAO
                              ↓
              honmono-api serving = θ_{t+1} only
```

Until every box below is closed, we do **not** have a world-class system — only a local demo.

---

## 2. Reference systems (studied carefully)

### 2.1 Templar / Gauntlet (Bittensor distributed LLM training)

**Shape:** Synchronous rounds (`windows` keyed to blocks). Miners pull checkpoint, train on **UID-assigned data pages**, compress **pseudo-gradients** (DeMo: DCT + top-k + error feedback), upload into a **put window** (R2). Peers gather others’ gradients, apply signed aggregate, step. Validators:

| Layer | What |
|---|---|
| Primary | `LossScore = L(θ) − L(θ + βΔ)` on eval data; subsample peers/round |
| Rating | OpenSkill (Plackett–Luce) so sparse eval still ranks peers over time |
| Proof of computation | Assigned shard `D_p`; compare score on `D_p` vs random `D_rand` → μ moving average |
| Fast filters | On-time put, format, **sync score** (sample params vs expected θ) |
| Penalties | Missing gradient ~75%, inactivity ~25%/window, bad sync ~75%, long inactivity reset |
| Payout | `final ∝ openskill_ordinal × binary_ma × sync`; **power-normalize positive only** → chain weights |

**Miner reality:** GPU-class (H100-class for their LLM). Continuous loop, not “submit once.”

**Take for Honmono:** put windows, LossScore, OpenSkill, sync checks, assigned-data PoC, slash rates, power-normalized weights. Skip LLM-only DeMo until our checkpoints are large enough to need it.

### 2.2 Macrocosmos — early FL experiment + IOTA (Subnet 9 evolution)

**Early FL experiment:** 8 miners, periodic gradient exchange with top-k compression; federated learners beat single-miner and approached data-parallel on GPT-2 150M. Validates: **aggregation > isolated training**.

**IOTA (current SN9 direction):** Hub-and-spoke **orchestrator**; **pipeline parallel** (miners own layers, not full model); activation exchange; validators **re-run** miner work and score cosine similarity on activations; compressed share then full sync epochs. Motivated by: full-model FL does not scale to frontier LLMs; winner-take-all package contests encourage hoarding.

**Take for Honmono:** Document detectors are **small** (starter CNN / ViT-base). Full-model data-parallel FL is the right starting point (Templar-like), **not** IOTA pipeline parallelism. Revisit layer-split only if we grow to multi-GB backbones. Keep the lesson: **orchestrated windows + reproducible validation beats pure trust**.

### 2.3 DSTRBTD

**Shape:** Incentivize compute + bandwidth + latency. **Butterfly all-reduce** among miners for gradient average. Unstable: wrong model → ban; slow → ban; missing → fallback local. **State loader:** abandoned unreliable P2P `load_state_from_peer`; interim = validator uploads global to **Hugging Face**. Progress: local vs global samples/epochs on WandB.

**Take for Honmono:** Prefer **validator-side merge + canonical object store / HF global repo** (DSTRBTD interim) over fragile miner all-reduce for v1. All-reduce is optional later for bandwidth-rich cohorts. Stability > purity.

### 2.4 Synthesis — what Honmono should be

| Decision | Choice | Why |
|---|---|---|
| Parallelism | **Data-parallel full model** (shared θ) | Doc models fit on one GPU/CPU; simpler than IOTA |
| Gradient exchange | **Validator aggregates** (Templar eval + DSTRBTD HF global) | Stable; auditable |
| Miner all-reduce | **Not v1** | DSTRBTD pain; add only if needed |
| Incentive | **Gauntlet-style** LossScore + ratings + sync + slash | Proven on permissionless Bittensor |
| Serving | **Only θ_t** | Product requirement |
| GPU | **Optional for starter; recommended for ViT+** | CPU consensus for validators |

---

## 3. What we already have (Phase 0)

| Component | Status |
|---|---|
| Canonical starter arch load | Done (`dt/canonical.py`) |
| Global checkpoint save/load + digest | Done (`dt/state.py`) |
| Delta update format + manifest | Done (`dt/update.py`) |
| LossScore-style scorer | Done (`dt/score.py`) — synthetic holdout |
| Clip + score-weighted merge | Done (`dt/aggregate.py`) |
| FileStore + block windows | Done (`dt/store.py`, `dt/windows.py`) |
| Miner / validator window loops | Done offline (`miner_loop`, `validator_loop`, CLI) |
| Regression gate + serving manifest | Done (`regression.py`, `serving_bridge.py`) |
| Offline round / simulate CLI | Done (`honmono dt …`) |
| CPU tests | `test_dt.py` + `test_dt_loops.py` |
| Docs sketch | `distributed_training.md` |

**This is still offline.** It does not yet talk to live chain, HF/R2, or the production validator process — but the window loops + FileStore mimic that shape.

---

## 4. What is NOT finished — Miner side

Treat each row as required for production DT.

### 4.1 Continuous miner process (partial)

- [x] Offline `run_miner_window` + `honmono dt miner-window` / `simulate` (FileStore, block windows)
- [ ] Long-running `honmono miner dt-run` (or `neurons/miner`-style loop) driven by **block height / windows**
- [ ] Register + read metagraph; follow `HONMONO_NETUID`
- [ ] Auto-pull latest **global θ** when behind (HF / R2 / owner URL)
- [ ] Catch-up: apply missed signed aggregates or re-download checkpoint (Templar catch-up / DSTRBTD state loader)

### 4.2 Data plane (partial)

- [ ] Real document training pipeline (sources / consented data / public released exams as **train** only)
- [x] **UID-seeded data assignment** (`assign_shard` + `synthetic_task_batches`) for offline PoC
- [ ] Damage augmentation aligned with serving distribution
- [ ] Calibration / temperature optional head updates under DT rules
- [ ] Dataset version pin in update manifest

### 4.3 Training step (partial)

- [x] Tiny SGD on synthetic tensors
- [ ] Production trainer: epochs/steps per window, AMP optional, grad clip, BN handling
- [ ] Device policy: CPU default; CUDA when present; fail closed on OOM
- [ ] Reproducibility seeds logged in manifest
- [ ] Optimizer state: v1 discard between windows; v2 checkpoint momentum if using DeMo-like methods

### 4.4 Update publication (partial)

- [x] Put **window** (blocks): `in_put_phase` / FileStore put; ignore outside put
- [x] Local FileStore keys `updates/round_{n}/{hotkey}/` (R2/S3/HF still missing)
- [x] dt1 encode string for commit callback (chain codec may land in parallel)
- [ ] Upload to object store (R2/S3/HF) with content-addressed key `round/uid/digest`
- [ ] Compression path when updates > ~50MB (top-k / chunked); starter may skip
- [ ] Manifest: hotkey, uid, round, global_digest, kind, data_shard_id, compress codec

### 4.5 Peer / sync hygiene (missing)

- [ ] Publish **sync sample** (few params) for validator sync score
- [ ] Refuse to train if local θ digest ≠ announced global
- [ ] Heartbeat / window participation metrics

### 4.6 What miners must stop doing (cutover)

- [ ] Arbitrary `model.py` packages as the paid path
- [ ] Private-then-public HF “whole package” contest as the only earn path
- [ ] Expecting serving to load *their* repo

**GPU:** Not mandatory for starter. For world-class ViT/doc transformers, publish **min GPU** in miner docs; keep CPU path for testnet.

---

## 5. What is NOT finished — Validator side

### 5.1 Windowed validator loop (partial)

- [x] Offline `run_validator_window` + `honmono dt validator-window` / `simulate`
- [ ] Replace (or dual-run beside) `score-competition` with live `dt-window` loop
- [x] Discover updates for round `t` from FileStore (chain pointers still missing)
- [x] Enforce put/sync window vs block time offline
- [x] Persist peer gauntlet state across windows (`peers.json`)

### 5.2 Evaluation stack (partial → need full Gauntlet)

| Piece | Now | Need |
|---|---|---|
| LossScore | Synthetic BCE | Real holdout pages; lane metrics (MCC, FA rate), not only BCE |
| Subsampling | Score all | Primary eval on random subset/round (cost) |
| OpenSkill | None | Plackett–Luce ratings + ordinal |
| Binary MA | None | Sign(score) EMA |
| Sync score | None | Param sample vs θ |
| PoC μ | None | Assigned shard vs random shard |
| Slash / inactivity | None | Templar-like rates |
| Power norm weights | Shares in JSON only | `set_weights` on chain each tempo |

### 5.3 Aggregation & global publish (partial)

- [x] Offline merge to folder
- [x] FileStore `put_global` + aggregate report; `publish-global` / dg1 string callback
- [x] Rollback if holdout MCC regression > ε (`regression.check_regression`)
- [ ] Multi-validator **consensus** on θ_{t+1} digest (all must merge same set)
- [ ] Signed aggregate record (who was included, scores, digests)
- [ ] Publish θ_{t+1} to canonical HF/R2 (`honmono/global-scan`, …)
- [ ] On-chain announce `dg1|<lane>|<round>|<digest32>` (live pallet write)

### 5.4 Serving bridge (partial)

- [x] `serving_bridge` manifest with `mode=distributed` + `global://` package_ref
- [x] `honmono dt serve-global` writes manifest JSON
- [ ] Live `serving` path loads **global checkpoint**, not top miner package
- [ ] API `PUT /v1/admin/serving` gets global ref after each successful round
- [ ] Version pin + health check (smoke predict) before cutover
- [ ] Shadow mode: log global vs old top-1 on sample traffic

### 5.5 Security (missing)

- [ ] Shape/dtype/key allowlist vs canonical
- [ ] Norm clip (done offline) + **cosine to median update** / trimmed mean option
- [ ] Reject duplicate deltas (Sybil copy) via PoC + digest uniqueness
- [ ] Stake / registration gates for update admission
- [ ] Rate limit updates per coldkey

### 5.6 Ops (missing)

- [ ] Holdout custody (owner secret, rotating, never miner-visible)
- [ ] Monitoring: loss curves, score distributions, participation, sync lag
- [ ] Dashboards (WandB/Prometheus) equivalent to Templar/DSTRBTD
- [ ] `chain doctor` checks for `dt1`/`dg1` paths

---

## 6. Rewarding mechanism — target design (Honmono Gauntlet)

Per window `t`, lane ℓ:

1. **Admit** updates with valid `dt1` commit, in-window, matching `dg1` parent digest, canonical keys.
2. **Fast fail:** format, sync threshold, duplicate digest → slash / zero.
3. **Primary:** on holdout `D`, `s_i = L(θ_t,D) − L(θ_t + β Δ_i, D)` (and/or MCC delta).
4. **PoC:** `μ_i` from assigned shard vs random.
5. **OpenSkill:** update ratings from ranked `s_i` on evaluated subset.
6. **Final score:**  
   `final_i = max(0, ordinal_i) × binary_ma_i × sync_i × μ_gate_i`
7. **Weights:** power-normalize `final_i` over positive peers → `set_weights`.
8. **Merge:** score-weighted (or trimmed) aggregate of positive `Δ_i` → publish `θ_{t+1}`.
9. **Smoothing:** 70/30 across windows optional (reuse exam smoothing intuition).

Empty window: keep previous weights; do not advance θ (or advance with no-op + burn policy).

---

## 7. Serving improvement loop (client-facing)

```text
Every successful window:
  validators agree on θ_{t+1}
  smoke-test on holdout + golden pages
  if regression > ε: reject publish, slash responsible set, keep θ_t
  else: publish global → serving workers hot-reload
  clients see better p_fake calibration / detection over time
```

Without regression gate + smoke-test, “combined weights” can make the product **worse**. That gate is non-negotiable for world-class.

---

## 8. Exam loop — retirement plan

| Phase | Exam | DT |
|---|---|---|
| Now | Default `HONMONO_TRAINING_MODE=exam` | Offline only |
| Dual-run | Still pays exam | Shadow scores + shadow global |
| Cutover | Read-only / training data publisher | Pays DT; serving = global |
| Remove | Delete ranking path | Sole mechanism; bump `MECHANISM_VERSION` + WeightsVersionKey |

Do **not** delete exam code until dual-run shows holdout + shadow traffic prefer global.

---

## 9. Build order (do not rush; quality gates)

### Milestone A — Real data offline (CPU)
1. Wire `train-local` to starter dataset / released competitions.  
2. Owner holdout folder format + score with MCC/FA not only BCE.  
3. Regression test: 2 honest miners → holdout improves over 5 rounds.

### Milestone B — Store + windows (testnet)
1. R2/HF global + update buckets.  
2. Block-tied windows; put deadline.  
3. `dt1` / `dg1` commitment codecs.  
4. Miner loop + validator loop on testnet **737** (mainnet **140**).

### Milestone C — Gauntlet incentives
1. OpenSkill + binary MA + sync + PoC.  
2. Slash rates + `set_weights`.  
3. Multi-validator identical merge digests.

### Milestone D — Serving cutover
1. API serves global only.  
2. Shadow then cutover.  
3. Mechanism bump; exam off.

### Milestone E — Harden
1. Trimmed/median aggregate; stronger anti-poison.  
2. Optional compression.  
3. Optional miner all-reduce cohort (DSTRBTD) if bandwidth exists.  
4. Docs, dashboards, miner GPU guide.

---

## 10. Explicit non-goals (v1)

- IOTA pipeline-parallel layer sharding (wrong scale for doc detectors now).  
- Trusting miner all-reduce without validator LossScore.  
- Paying for HF package beauty contests under DT mode.  
- Requiring H100s for starter testnet.

---

## 11. One-page scoreboard (updated)

| Area | % done | Blocker |
|---|---|---|
| Offline math loop | ~95% | Real pages optional via `--sources`; synthetic task signal green |
| Miner production | ~85% | Window loops + FileStore + **HF push** + dt1 |
| Validator production | ~90% | Gauntlet + HF pull/push + merge receipts + set_weights bridge |
| Global publish | ~90% | FileStore + **HF mirror** + dg1 + regression gate |
| Serving improvement | ~85% | `hf://` / `global://` resolve + materialize; API wired |
| Rewards on chain | ~70% | `chain_bridge.submit_dt_weights` when `HONMONO_TRAINING_MODE=distributed` |
| Anti-poison / PoC | ~80% | clip + sync + PoC + **trimmed-mean** + merge_digest |
| Observability | ~20% | logs + aggregate receipts; dashboards still open |

**Bottom line:** HF is the canonical remote object store. Live repo: `HONMONO_DT_HF_REPO=honmonolabo/monodetector` (public); dashboards remain optional polish.

---

## 12. Immediate next implementation slice (recommended)

1. ~~Stub miner/validator window loops against local filesystem mimicking R2.~~ **done**  
2. ~~Golden test: 5 windows, holdout improves, payout → helpful miner.~~ **done**  
3. ~~Gauntlet (OpenSkill-lite, sync, PoC) + dt1/dg1 codecs + live ticks.~~ **done**  
4. ~~HF object store + trimmed-mean + merge receipts + API resolve.~~ **done**  
5. Point validators/miners at `honmonolabo/monodetector` on testnet 737 (then 140) and dual-run.

Then: cutover `HONMONO_TRAINING_MODE=distributed`.
