# Mentor subnet revision (post top-10 cutover)

Date: 2026-12-17. Mentors: **Templar/Gauntlet**, **Macrocosmos IOTA (SN9)**, **DSTRBTD**.  
Product path: DT-only. **HARD CAPS:** one Δ per hotkey per lane per put window · **top 10** paid · architecture fixed — not multi-model ([miner_caps.md](miner_caps.md)).

---

## What we matched (solid)

| Mentor idea | Honmono status |
|---|---|
| Templar LossScore on holdout | Done |
| Templar OpenSkill-lite + binary MA + sync + PoC | Done (lite OpenSkill; sync_sample required; PoC uses metagraph UID) |
| Templar put/sync windows + slash | Done (miss + inactivity + bad sync wired) |
| Anti-Sybil / anti-copy | Registered hotkeys + one per coldkey; whole-vector projection cosine; live updates must match `dt1` |
| Median-relative Δ scale | Done (`HONMONO_DT_MEDIAN_SCALE`) |
| Allowlist fail-closed on API outage | Done (lock when configured API unreachable + no cache) |
| Templar power-norm positive payout | Done + **hard top-10** |
| Templar / Covenant: select top contributors each round | Done (`DT_PAID_TOP=10`) |
| DSTRBTD: HF as canonical global state | Done (`HfDtStore`) |
| Validator-side merge (not fragile P2P all-reduce) | Done |
| Serving only improved global θ | Done + regression gate |
| Exam package contests retired | Done (default `distributed`) |

---

## Still missing for world-class (priority order)

### P0 — must have before calling mainnet “live” (ops)

1. **Real `HONMONO_DT_HF_REPO` + token on testnet 737** (mainnet netuid **140**) — **live**  
   Canonical public repo: [`honmonolabo/monodetector`](https://huggingface.co/honmonolabo/monodetector) (θ₀ under `dt/global/scan/r0/`).  
   Env: `HONMONO_DT_HF_REPO=honmonolabo/monodetector`. Check: `honmono dt doctor`.

2. **Private rotating holdout in validator custody** — **code ready; synthetic off by default**  
   Set `HONMONO_DT_HOLDOUT_ROOT` + strong `HONMONO_DT_HOLDOUT_SECRET`.  
   `HONMONO_DT_ALLOW_SYNTHETIC=1` only for CI. Default `HONMONO_DT_HOLDOUT_N=32`.

3. **Multi-validator agreement on `merge_digest`** — **code ready**  
   Default `HONMONO_DT_MERGE_QUORUM=2`. Solo FileStore/testnet: set `=1`.

4. **UID → metagraph wiring in live miner** — **code ready**  
   `resolve_miner_uid`; `miner-live --uid` optional (auto from wallet hotkey). Catch-up reports `lag` / `caught_up`.

### P1 — remaining polish

5. **Subsample peers per window** — knobs ready (`HONMONO_DT_EVAL_SUBSAMPLE`); default scores all.

6. **OpenSkill in payout** — **done (lite)**: ordinal × gates when rating &gt; 0; LossScore still required positive. Full `openskill` package still optional.

7. **Serving smoke before publish** — **done** (materialize + predict smoke; rejects window on fail).

8. **Real-data PoC** — **done** (`poc_batches_for_uid` prefers corpora shards).

9. **SparseLoCo / compression**  
   Only if checkpoints grow (ViT-large+). Skip for starter CNN.

10. **Default backbone `doc_forensic`** — **done** (CI pins `starter` via `tests/conftest.py`).

### P2 — IOTA lessons (mostly “don’t copy blindly”)

10. **No pipeline-parallel layers** — correct for doc detectors.  
11. **Orchestrator visibility** — we use block windows + HF, not a FastAPI hub. Optional later: owner “round status” API for dashboards.  
12. **CLASP-style pathway credit** — N/A until layer split.

### P3 — DSTRBTD / ops polish

13. **WandB / Prometheus dashboards** — **shipped skeleton**: `honmono/dt/telemetry.py` + `telemetry/docker-compose.yml` (Grafana dashboard “Honmono DT”). Wire live miner/validator scrapes; expand panels as needed.  
14. **R2 option beside HF** — HF is enough; R2 if HF rate limits bite.  
15. **Auto-update miner/validator runners** (pm2-style) — ops, not mechanism.  
16. ~~**Delete legacy exam modules**~~ — **done**.

---

## Payout (locked)

- Each sync phase: rank by Gauntlet final score.  
- **Pay and merge at most 10** positive contributors (`HONMONO_DT_PAID_TOP`, default 10).  
- Power-normalize those 10 → `set_weights`.  
- θ_{t+1} only includes their clipped/trimmed Δ (after regression gate).  
- Cadence: IOTA / SN9 tempo, **360 blocks** (~72 min @ 12s). Miners update, train, and submit before the score phase.

---

## Verdict

Mechanism shape follows Templar/Gauntlet for a small detector, with HF as the θ mirror and IOTA’s lesson (no package WTA / no pipeline PP).  

**Not world-class on mainnet until P0 is closed** (live HF, real holdout, multi-validator merge agreement, metagraph-native miner). P1 makes it robust under adversarial load.
