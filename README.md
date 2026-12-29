<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/logo.svg" />
    <img src="assets/logo.png" alt="Honmono" width="96" />
  </picture>
</p>

# Honmono subnet

Honmono is a Bittensor subnet for document-forgery detection (MIT licensed, mechanism `1.5.0-dt`). We train one shared detector for each lane and serve that detector to customers. The public site is [honmono.io](https://honmono.io). The customer API is [https://api.honmono.io](https://api.honmono.io). This repository contains the open subnet protocol, miner loop, scoring, consensus, publisher verification, and Docker validator launcher; the compiled validator runtime image is distributed as a hardened container (`bateesa/validatot`).

Honmono owns the architecture. Miners do not submit custom models. They download the published checkpoint `θ`, train a local update `Δ = θ_local − θ` on real pages, commit a window-scoped digest on chain during the put phase, and reveal the matching bytes to their own Hugging Face repo during the reveal phase. Validators score updates on private holdouts, agree on the update set and rounded median scores via signed receipts, pay and merge the top contributors into `θ_{t+1}`, and set combined chain weights once per window. Customer uploads never enter any training or validator holdout.

Mainnet is netuid **140** on `finney`. Testnet is netuid **737**. Published shared weights live at [honmonolabo/monodetector](https://huggingface.co/honmonolabo/monodetector) (read-only for miners and non-owner validators). The three lanes are `scan` for flat scans and photocopies, `photo` for phone shots and ID cards, and `digital` for born-digital pages and PDFs.

`HONMONO_DT_COMMERCIAL_ONLY` defaults to **`0`** so **all required full-size lane datasets** are active and enforced (`HONMONO_DT_REQUIRE_ALL_LANE_DATASETS=1`). Miners generate their seeded local commercial baseline (`python scripts/generate_commercial_corpora.py --root "$HONMONO_DATA_ROOT" --seed <UNIQUE_INT>`) and pull all Hugging Face corpora (`honmono dt datasets-pull --include-large` — `doc_protocol`, `aiforge_doc`, `aiforge_doc_v2`, `realtext_v2`, `tamperflow`; do **not** use `--smoke`). Missing datasets, undersized folders, frozen-backbone / low-capacity updates, or `< 20` training steps are rejected **before model evaluation** (`0` eval, `0` reward). No training images are bundled in this repository.

## Mining

- **Registration:** **1 TAO** on netuid **140** (`finney`).
- **Training dataset access:** **1 TAO** sent to `5Ft46GzDDo9NdPXxpE4sA4CWRpbQ3wtpxH6E2RQkYdgF7YQV` — **pay from the coldkey that owns your miner hotkey** so we can match your payment.
- We're starting with distributed training of forged-document detector models. Training specs, scoring, and dates will be posted in `#announcements`.

A miner registers a hotkey, pulls the latest published `θ` for its lane(s) (pinned by the owner's multi-lane `dg2` on chain), and runs `honmono dt miner-live`. The architecture is fixed (`doc_forensic` / `convnext_atto`). Only one hotkey per coldkey is paid per lane (best score wins). The admin must allow the hotkey before it can be paid; until then the miner can train, commit, and reveal, but receives no share.

Bittensor gives each hotkey one 128-byte commitment slot per subnet. Honmono's `dt2` commitment packs **all active lanes (`scan`, `photo`, `digital`)**, the current window index, the miner's repo (`HONMONO_DT_MINER_HF_REPO`), and a combined digest covering both `model.safetensors` and `manifest.json` into that single slot. Commits are batched at a quota-safe interval (`HONMONO_DT_MIN_COMMIT_INTERVAL_BLOCKS=30`, plus a final flush near the put deadline) so miners stay well inside Bittensor's 31-commit/epoch quota.

Each lane is scored independently on its own holdout. A miner improving multiple lanes can be paid on every lane it improves. Under `honmono validator run`, each published lane contributes one third of the chain weight, and any unpublished, rejected, or diverged lane burns its third.

Full miner setup, datasets, and commands: [docs/README_MINER.md](docs/README_MINER.md) · [docs/miner_setup.md](docs/miner_setup.md).

## Validation

A validator registers a hotkey, stakes until it has a validator permit, and runs **one** `honmono validator run` process covering all three lanes (`scan`, `photo`, and `digital`). Do **not** run three separate single-lane `validator-live` processes on the same wallet — Bittensor enforces a 100-block `set_weights` rate limit, so independent processes overwrite each other's weights.

- **No shared HF write token & permissionless permit voting (Option 1):** Validators read [honmonolabo/monodetector](https://huggingface.co/honmonolabo/monodetector) read-only and exchange sr25519-signed consensus receipts via `https://api.honmono.io` — any validator with an on-chain `validator_permit` can submit votes (`POST /v1/dt/receipt`) and read all public votes (`GET /v1/dt/receipts`) without an owner-issued token (optional `HONMONO_VALIDATOR_TOKEN` still works for admin endpoints). Each vote signs the final payout `shares` and full settings fingerprint (`params_digest`); median consensus caps any single validator's weight at 45% (50% with 2 validators) and requires rough validator agreement within `0.35`. Every non-genesis model (`round >= 1`) requires validator quorum backing and takes effect only at the next window boundary. Once quorum agrees, `honmono-api`'s out-of-band publisher (`python -m app.dt_publisher`) deterministically merges `θ_{t+1}`, pushes it to Hugging Face, and serves the verified digest on `GET /v1/dt/globals`.
- **Per-validator private holdouts:** Each validator keeps its own local holdout under `HONMONO_DT_HOLDOUT_ROOT` and its own local `HONMONO_DT_HOLDOUT_SECRET` (rotated per validator hotkey). Validators do not need to share a holdout secret; consensus converges on stake-weighted median rounded scores via immutable `raw_scores`.
- **Window execution:** In the score phase, the validator syncs `θ_t` from `dg2` first, loads in-window `dt2`/`dt1` commits (`commit_block >= put_start` and `window == widx`), pre-checks sizes and pins the HF revision before downloading only `model.safetensors` and `manifest.json`, verifies `manifest.hotkey == committing_hotkey` and the combined digest, scores each window **once** in a single forward pass with cached parent metrics (caching pending state across await polls so peers are never re-scored or re-slashed), reconciles the stake-majority update set and median rounded scores, merges the top 10, checks a separate rotated gate split + serving smoke test, and sets combined weights **once per window** (with `Keeper` refreshing once per chain epoch).

Full validator setup and live commands: [docs/README_VALIDATOR.md](docs/README_VALIDATOR.md) · [docs/validator_setup.md](docs/validator_setup.md).

## Windows

Each window is 360 blocks (~72 minutes):
- **Blocks 0–59 (update):** miners pull the latest `dg2`-pinned `θ` and rebase.
- **Blocks 60–239 (put):** miners train at 512 px and commit window-scoped multi-lane `dt2` on chain.
- **Blocks 240–299 (reveal):** miners upload the committed `model.safetensors` and `manifest.json` to `HONMONO_DT_MINER_HF_REPO`.
- **Blocks 300–359 (score):** validators pull pinned reveals, score, reach consensus, merge, publish `θ_{t+1}` + `dg2`, and set combined weights once.

## Scoring, penalties & rewards

With `Δ = θ_local − θ`, validators step forward to `θ + β·Δ` (`β = 0.25`) on a 256-image 512 px holdout `D` and compute:

```
LossScore(Δ) = L(θ, D) − L(θ + β·Δ, D)
Score(Δ)     = LossScore(Δ) + 0.5 · ΔMCC + 0.25 · ΔMaskLoss
```

- The MCC and mask terms are always enabled (companion masks under `holdout/{lane}/masks/`). Any drop in MCC (`ΔMCC < 0`), False Alarm jump `> 3%`, or Balanced Accuracy drop `> 1%` zeroes a positive score. Per-dataset holdout slices aggregate via **Harmonic Mean** (any failing slice zeroes the score). Updates are clipped to `DT_CLIP_NORM` before scoring and checked for capacity (`delta_norm ≥ 1e-4`, `≥ 50%` trainable layers updated, top-2 layer energy `≤ 85%`, safe BatchNorm `running_var > 1e-6`, `train_steps ≥ 20`) **before** evaluation.
- Proof of compute runs loss-only BCE on assigned vs. secret random shards at 512 px **independently per lane dataset** and is folded into consensus scores before `agreed_shares` (failing PoC zeroes strict-mode payout).
- Unregistered, unallowed (checked **before** HF download and evaluation), incomplete/undersized-dataset, low-capacity, late, wrong-window, legacy windowless `dt1`, spoofed-manifest, non-finite, copied (`pairwise cosine ≥ 0.90`, `subspace cosine ≥ 0.965`, or matching another miner's prior stalled-window reveal or any winning update from the last 5 rounds), or non-improving updates receive zero share and are excluded from the merge.
- Only one hotkey per coldkey is paid per lane (best score wins).
- **Fair Day-1 payouts:** New miners start at full participation (`binary_ma = 1.0`) and are paid directly from each window's contribution score (`score²` normalized across the top 10, with equal scores split evenly — zero 4-week ramp and zero hotkey alphabetical bias).
- Every valid on-time miner counts as active (miners outside the top 10 are never punished as absent). Each genuinely missed window multiplies `binary_ma` by `0.75` once (and diagnostic rating `μ` by `0.95` once). A malformed update or failed sync check slashes `sync_score` and `binary_ma` by `0.75`.
- Payment requires a positive score, `sync_score ≥ 0.5`, and `binary_ma > 0`. At most the **top 10** admitted updates are paid and merged into `θ_{t+1}`.
- If the merged candidate's MCC drops by more than `0.05` on the disjoint rotated gate split, `θ_{t+1}` is not published and that lane's third is **burned** (sent to burn UID 0).

## Run

**Validator (recommended — hardened compiled Docker image with mainnet defaults baked in):**
```bash
docker run -d --name honmono-validator --restart unless-stopped \
  --read-only --cap-drop=ALL --security-opt=no-new-privileges:true \
  --shm-size=2g --tmpfs /tmp:rw,noexec,nosuid,size=2g \
  -p 127.0.0.1:9108:9108 \
  --env-file /opt/honmono-validator/.env \
  -v /var/lib/honmono:/var/lib/honmono \
  -v /opt/honmono-validator/wallets:/wallets:ro \
  bateesa/validatot:latest
```

**From source (miners & developers):**
```bash
git clone https://github.com/Honmono-ai/Honmono_io
cd Honmono_io
python3.12 -m venv .venv && source .venv/bin/activate
pip install -e '.[chain,torch]'
cp .env.example .env
./scripts/set_network.sh main
```

Use `./scripts/set_network.sh test` for netuid 737. Then follow [docs/README_MINER.md](docs/README_MINER.md) or [docs/README_VALIDATOR.md](docs/README_VALIDATOR.md).
