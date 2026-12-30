# Real corpora + multi-domain backbone

Honmono trains **one shared detector per lane** on **real document-forgery
datasets pulled from Hugging Face** (not Google Drive).

## Hugging Face sources & mandatory all-lane dataset training

`HONMONO_DT_COMMERCIAL_ONLY` defaults to **`0`** so **all lane corpora are active and considered**.

> **Mandatory full-lane & anti-gaming rules (`HONMONO_DT_REQUIRE_ALL_LANE_DATASETS=1`):**
> A miner MUST mount and train at full capacity on **every required full-size dataset for their chosen lane** (do **not** use `--smoke` for live mining):
> - **Full dataset sizes enforced:** Every dataset must meet its verified minimum sample count (`commercial_* >= 100`, `aiforge_doc >= 5,000`, `aiforge_doc_v2 >= 2,000`, `realtext_v2 >= 10,000`, `tamperflow >= 1,800`, `t_sroie >= 1,200`, `ostf >= 500`, `tampered_ic13 >= 450`, `rtm >= 10,000`).
> - **Pre-evaluation gate (0 evaluation, 0 reward):** Validators verify `manifest.json` (all required lane datasets, full `dataset_counts`, `train_steps >= 20`) AND delta capacity (`delta_norm >= 1e-4`, `>= 50%` of trainable model layers updated — blocking frozen-backbone / head-only gaming) **before** evaluating the model.
> - **Ungameable holdout & PoC verification:** Validators score across **every dataset slice independently using Harmonic Mean** (any slice failing BCE, MCC, Balanced Accuracy, or False Alarm Rate zeros the score) and verify per-dataset assigned-vs-random Proof-of-Compute.

| Lane | Required datasets (100% downloadable / generatable) | Total real train samples | Optional local extra |
|---|---|---:|---|
| `scan` | `commercial_scan` (128+), `aiforge_doc` (6,378), `aiforge_doc_v2` (2,453), `t_sroie` (2,747), `rtm` (13,979), `tamperflow` (2,307) (**6**) | **~27,992+** | `fantasyid` (restricted Zenodo) |
| `photo` | `commercial_photo` (128+), `tampered_ic13` (639), `rtm` (13,979), `realtext_v2` (13,500) (**4**) | **~28,246+** | `fantasyid` (restricted Zenodo) |
| `digital` | `commercial_digital` (128+), `realtext_v2` (13,500), `rtm` (13,979), `ostf` (639), `aiforge_doc` (6,378) (**5**) | **~34,624+** | — |

| Catalog key | Source | License | Commercial OK? | Lanes |
|---|---|---|---|---|
| `commercial_*` | `HONMONO_DATA_ROOT/commercial/{scan,photo,digital}` (`scripts/generate_commercial_corpora.py`) | Proprietary / CC0 | **Yes** | `scan`, `photo`, `digital` |
| `doc_protocol` | [`Jason37437/Doc-Protocol-Data`](https://huggingface.co/datasets/Jason37437/Doc-Protocol-Data) (public HF) | Academic (`t_sroie`, `ostf`, `tampered_ic13`, `rtm`) | No | `scan`, `photo`, `digital` |
| `aiforge_doc` | [`Scam-AI/AIForge-Doc-v1`](https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v1) (gated=auto HF) | `CC BY-NC-SA 4.0` | No | `scan`, `digital` |
| `aiforge_doc_v2` | [`Scam-AI/AIForge-Doc-v2`](https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v2) (gated=auto HF) | `CC BY-NC-SA 4.0` | No | `scan` |
| `realtext_v2` | [`vankey/RealText-V2`](https://huggingface.co/datasets/vankey/RealText-V2) (public HF) | `CC BY-NC 4.0` | No | `photo`, `digital` |
| `tamperflow` | [`kriyam-ai/kriyam-tamperflow`](https://huggingface.co/datasets/kriyam-ai/kriyam-tamperflow) (public HF) | `CC BY-NC 4.0` | No | `scan` |
| `fantasyid` | Official Idiap Zenodo record (restricted manual access; local mount optional) | Idiap FantasyID | **Yes** | `photo`, `scan` |

To prepare all required datasets for every lane:

```bash
export HONMONO_DATA_ROOT=/data/honmono-corpora
export HF_TOKEN=…   # required for auto-gated AIForge-Doc-v1 / v2 (click Accept on Hub)

# 1. Generate local commercial baseline packs (scan, photo, digital)
python scripts/generate_commercial_corpora.py --root "$HONMONO_DATA_ROOT" --per-class 64

# 2. Pull all Hugging Face corpora (doc_protocol, aiforge_doc, aiforge_doc_v2, realtext_v2, tamperflow)
honmono dt datasets-pull --include-large
```

## Pull + train

```bash
export HONMONO_DATA_ROOT=/data/honmono-corpora
export HF_TOKEN=…   # optional; raises rate limits

# light local fixtures (KB) — preferred for e2e / CI
python scripts/make_fixture_corpora.py --root /tmp/honmono-corpora
export HONMONO_DATA_ROOT=/tmp/honmono-corpora
python scripts/e2e_dt_pipeline.py --data-root "$HONMONO_DATA_ROOT"

# optional HF pulls (multi-GB — only when you want real packs)
honmono dt datasets-pull                 # default: fantasyid only
honmono dt datasets-pull --names doc_protocol
honmono dt datasets-pull --smoke --names aiforge_doc   # gated + HF_TOKEN
honmono dt datasets-pull --smoke --names realtext_v2   # forged part000 + pristine part002
honmono dt datasets-pull --include-large               # RealText-V2 + TamperFlow
```

## Domains → lanes

| Need | Lane | HF corpora |
|---|---|---|
| Banking / receipts | `scan` | AIForge-Doc, T-SROIE (via doc_protocol) |
| Academic / general docs | `digital` | RealText-V2, RTM (via doc_protocol) |
| ID / phone | `photo` | FantasyID-real, TPIC-13 (via doc_protocol) |
| Holdout | test splits | OSTF + Doc-Protocol test packs |

## What we train (production note)

| Backbone | Architecture | Size | Production |
|---|---|---|---|
| `starter` (CI default) | Residual CNN + fixed high-pass; page logit + mask | ~1.3M | Usable on CPU; not SOTA under heavy AIGC edits |
| `doc_forensic` | ConvNeXt-atto (timm) + high-pass stem; dual heads | ~3.5M | **Preferred** for banking/scan/photo when holdout MCC is strong |
| `adcd` | Alias → `doc_forensic` until DocRes/ADCD-Net weights are vendored | — | Stand-in only |

World-class accuracy still needs real holdout + enough train steps; the serving path (`materialize_serving_package` → API workers) is production-ready for either backbone once metrics clear the gate.

Networks: testnet **737** / mainnet **140** — [networks.md](networks.md). The admin will allow miners before they can be paid.

## Canonical backbone

| Env | Meaning |
|---|---|
| `HONMONO_DT_BACKBONE=starter` | Small CNN (CI default) |
| `HONMONO_DT_BACKBONE=doc_forensic` | ConvNeXt-atto + high-pass (ADCD-inspired) |
| `HONMONO_DT_BACKBONE=adcd` | Alias → `doc_forensic` until DocRes weights are vendored |
| `HONMONO_DT_DOC_VARIANT` | timm name (default `convnext_atto`) |
