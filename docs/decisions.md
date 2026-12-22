# Decisions (Historical Archive + Current 1.5.0-dt Notes)

> **Historical note:** The table under "Settled" below documents the retired legacy exam protocol for archive reference only. The live subnet runs **mechanism `1.5.0-dt`** (distributed training) — see [README.md](../README.md) and [docs/README_VALIDATOR.md](README_VALIDATOR.md) for current rules.

**Product mechanism `1.5.0-dt` (DT):** shared θ per lane; one Δ per hotkey per lane per put window; **top 10** paid/merged (Day-1 merit pay); unpublished lane thirds **burned to UID 0** (F17); architecture fixed. Canonical HF: [`honmonolabo/monodetector`](https://huggingface.co/honmonolabo/monodetector).

## Settled

| Topic | Decision | Reason |
|---|---|---|
| Task | Forged or genuine, plus a pixel mask of the edit | Buyers act on a page, and they need to see which field moved |
| Lanes | `scan`, `photo`, `digital` | A scan detector fails on a phone photo and on a lossless PNG. PAD-IDCard and TALIU are the evidence |
| One interface | Every lane is an image and a mask | Validators stay simple, and a miner can share a backbone |
| PDF | The owner stores the PDF, a page image, and a 16-number vector. Miner code never parses the PDF | The vector keeps fonts, extra saves and JavaScript. The image keeps the pixels. One parser, so every validator sees the same numbers |
| Fit | Letterbox is the default | A centre crop drops stamps, signatures, and the MRZ. Stretch changes the aspect ratio |
| CPU | Validators run every model on one CPU thread, float32 | A GPU disagrees with another GPU. Docs-Insights (SN84) extracts documents on GPUs; Honmono does not |
| Copy | Identical digest, near-identical exam outputs, or safetensors cosine ≥ 0.999 with relative L2 ≤ 1e-3; near-clones need a score margin; one hotkey per coldkey | Byte-flipped / one-file clones of the leader must not take most of a lane |
| Source ledger | `used_pages.json` hashes; no matched pair halves in one exam; sandbox restarts every 32 pages | Stops cross-round memorization and in-exam diffs |
| Speed | Soft band to 2× the limit, then zero | Hard cliffs split validators on different hosts |
| Exam PDFs | Not published with the exam (opt-in `retain_source_pdf`) | Avoids releasing passports and raw ID bytes |
| Owner trust | Owner builds and locks the exam; only the owner hotkey is excluded from mining | Participants must treat the owner as trusted for custody (M5) |
| Exam custody | Prefer `publish --seal` then `reveal-key` at the reveal block | Ciphertext can sit in the store early; the key does not |
| Serving | API runs packages in Docker by default (`HONMONO_API_SANDBOX=local` for probes) | Untrusted miner code must not sit next to customer uploads |
| Digital decode | One `rasterize_pdf` / `decode_digital` path for exams and API | Rankings must match what customers send |
| False alarms | Linear scale, zero at 50% | A step at 2% cut a score in half for one extra page |
| Correctness | max(0, MCC) | A coin flip does not earn 0.5 |
| Unpaid lanes | Folded into miners who scored | The owner is not paid for an empty lane |
| Mix | At least 3 document types and 2 countries, no type over half | One country's invoices is not a document exam |
| Starter | Small CNN plus three fixed high-pass kernels | Document edits hide in the noise residual. The starter is a baseline, not the winner |
| Damage | Different chains per lane, same draw for genuine and forged | JPEG-only models die under resize and on PNG. Damage must not be a label |
| Genuine photocopy | Not a forgery | FIDO treats an unedited copy of a genuine document as genuine |
| Unseen | 20% of forgeries from families absent from `generators.json` | Stops memorising last round's Photoshop action |
| Item failures | Over 1% scores 0. Below that, a failure counts as `p_fake` 0.5 | One bad file is not fatal. A crashing model is |
| Unpaid share | Returned to miners who scored this round | The owner does not gain when a lane is empty or a miner leaves |
| Timing | Three blocks, announced on chain | Every validator derives the same cutoff |
| Digest on chain | First 32 hex characters of sha256 | The commitment slot is 128 bytes |
| Netuid | Testnet **737**, mainnet **140**; `HONMONO_NETUID` (0 = unset). Switch with `scripts/set_network.sh` | Do not reuse another subnet's id; confirm on-chain identity before mining |
| DT miner updates | **HARD CAPS:** One Δ per hotkey per lane per put window; top 10 paid; architecture fixed — not multi-model | Mentor/Templar-style; no multi-model packages on the paid path · [miner_caps.md](miner_caps.md) |
| Gauntlet top-k | Default top **10** positive scores paid + merged (`HONMONO_DT_PAID_TOP`) | Matches mentor-style focused payout |
| Tags | `dt1` update commits (legacy `ds1`/`dc1` retired with exam contests) | Distinct from any other subnet's commitments |
| Coldkey cap | One paying hotkey per coldkey per lane; best score wins | Stops one operator farming ranks from many hotkeys (C2) |
| Package rlimits | Fetcher runs YAML/AST/safetensors checks in a child with CPU/memory caps | A poisoned package must not OOM the validator process (C1) |
| Shortcut audit | Refuse to lock when a trivial model's AUC is too high on the built exam | Catches label leaks before the digest is on chain (C3) |
| Sandbox digest | Set `HONMONO_SANDBOX_IMAGE_DIGEST` so every validator runs the same image bytes | A mutable tag can drift between hosts (H3) |
| Empty first round | If nobody is payable and there are no previous weights, burn UID 0 | Keeps the validator active without inventing winners (M2) |
| Serving provenance | `serving export` requires `lane_digest` on the top package per lane | Customer workers must pin the same package fingerprint (M3) |
| Mainnet publish | Finney/mainnet requires `publish --seal --key-out` | Plaintext on the store before reveal is a custody leak (M5) |
| Mask IoU | Location scores via masks on the stored page; predictions are untransformed to that grid | IoU on the model grid alone missed edits after letterbox (M1) |
| PDF raster | Optional `pypdfium2` for high-fidelity digital pages | Same decode path when installed; Pillow fallback otherwise (M4) |
| Location masks | Missing / empty true masks count as IoU 0; edits damage removed stay skipped | Stops farming location by answering only easy edits (N1) |
| Speed soft band | Soft scale to 2× the limit, then zero; early-stop only past the hard cliff | Hosts near the limit still agree (N2) |
| Copy mistakes | Shared-mistake Jaccard + absolute improvement margin | Near-clones cannot free-ride on the leader's outputs (N3) |
| Shortcut geometry | Audit feature vector includes PNG width/height/aspect | Catches aspect-ratio label leaks before lock (N4) |
| PDF scale | Choose pdfium scale from page points so rendered long edge ≤ max_side; refuse >14400 pt | Avoids a memory bomb from absurd MediaBoxes (N5) |
| Time budget | Charge every sandbox restart boot; cap models/lane; stratify subset by slice; hard end-block deadline | Validators finish the same set inside the window (N6) |
| Roster pin | OfflineChain `snapshot(at_block=)` filters by `since_block`; live SDK still falls back to a saved live snapshot until archive metagraph is wired | Every offline validator scores the same registered set (N7) |
| Mainnet digest | Finney/mainnet refuses scoring without `HONMONO_SANDBOX_IMAGE_DIGEST` | A mutable tag must not drift on mainnet (N7) |
| Serving fail-closed | No LocalLauncher fallback when docker is missing; digest match is exact; `serving export` requires `--validators` or `--allow-unsigned` | Customer workers must not run unsandboxed or unsigned packages (N8) |
| Burn UID | Empty-round burn uses the owner's registered uid when available | Keeps the validator active without inventing a fixed uid (M2) |
| Sealed AEAD | Streamed XOR+HMAC (chunked keystream); `notes.sealed_sha256` signed before lock; refuse unfiltered extract | Ciphertext integrity + bounded RAM + no path traversal (M5) |
| Cleared partial | A partial whose mask is fully damaged away is relabelled genuine | Detection must not score a clean page as forged (M1) |
| Page cap | Factory `max_side` shares `_MAX_SIDE` (2048) with the API | Exam and serving pages match |
| Forgery base | Sidecar `base` / `base_hash` recorded in the used-pages ledger | Later rounds cannot reuse a forgery's genuine base (H1) |
| Decode isolation | API PDF/image decode runs under an address-space cap | Absurd MediaBoxes cannot OOM the API worker (N5) |

## Distributed training (in progress)

| Topic | Decision | Reason |
|---|---|---|
| Direction | Shared canonical detector per lane; miners submit weight deltas; clients serve one global checkpoint | Exam-ranked independent packages do not produce a combined model |
| Patterns | Templar-style holdout loss improvement + score-weighted merge; robust clip | Plain FedAvg is poisonable; see docs/distributed_training.md |
| Hardware | CPU-first for starter; GPU optional via `HONMONO_DT_DEVICE=cuda` | Document starters train on CPU; larger backbones recommend GPU |
| Product path | Distributed training only (mechanism 1.5.0-dt) | No exam package contests for pay or serving |
| Unpaid lane share | Burned (`__burn__` → UID 0) | Single rule across code and docs (F17); owner does not profit from unpublished lanes |
| Flag | `HONMONO_TRAINING_MODE=distributed` default | Owner can enforce `WeightsVersionKey` (`10500` for 1.5.0-dt) |
| Windows | 360-block IOTA tempo with update / put / reveal / score phases | Miners rebase and submit before validators score |
| Commitments | Multi-lane window-scoped `dt2` miner updates, multi-lane `dg2` global pin (legacy `dt1`/`dg1` decoded) | Fits all 3 lanes in Bittensor's single 128-byte commitment slot per hotkey (V3/V9) |
| Rewards | Day-1 merit pay → **top 10** → power-norm → `set_weights` | Only best contributors improve served θ and get paid (F5) |
| Serving | Global θ via `hf://honmonolabo/monodetector@…/dt/global/{lane}/rN` / materialize | Customers never load a miner’s private package |
| HF repo | `HONMONO_DT_HF_REPO=honmonolabo/monodetector` (public) | DSTRBTD-style canonical global on HF |
| Mentors | See [mentor_revision.md](mentor_revision.md) | Templar/IOTA/DSTRBTD gap list after cutover |

## Open

1. **Assigned netuid.** Speed limits are 1500 ms, 1500 ms and 2000 ms on one CPU thread. Measure them on the reference machine before competition 0 and adjust only with a mechanism bump.
2. **Field names beyond the family.** `source` is the forgery family and is 10% of the lane. Amount, date, portrait, MRZ and signature are still only recorded.
3. **Identity-card security features** that need UV or tilt. Out of scope for a single RGB page.
4. **Resubmission fee.** None in version 1. Add an alpha burn if commitment spam appears.
5. **License** — MIT (`LICENSE` + `pyproject.toml`), with commercial-only dataset enforcement (`HONMONO_DT_COMMERCIAL_ONLY=1` by default on mainnet 140; D13).

## Mainnet launch verification checklist

- [x] `honmono chain doctor` + `honmono dt doctor --live` on netuid 140.
- [x] Validators publish θ to `honmonolabo/monodetector`; miners sync + put multi-lane `dt2`.
- [x] Sealed holdout + `HONMONO_DT_MERGE_QUORUM≥2` + multi-validator fairness tests (`tests/test_dt_fairness_audit.py`).
- [x] Serving push / API materialize from `hf://honmonolabo/monodetector@…`.
- [x] Admin eligibility allowlist gate for 737 / 140.
