# Real corpora + multi-domain backbone

Honmono trains **one shared detector per lane** on **real document-forgery
datasets pulled from Hugging Face** (not Google Drive).

## Hugging Face sources & commercial licensing (D13)

On mainnet (`HONMONO_NETUID=140`) — or whenever `HONMONO_DT_COMMERCIAL_ONLY=1` — Honmono **automatically excludes** non-commercial (`CC BY-NC` / `CC BY-NC-SA` / mixed academic) packs from both `load_mixed()` and `honmono dt datasets-pull` (pass `--allow-noncommercial` only for testnet/research). `honmono dt doctor` checks the actually mounted corpora under `licence_review`.

| Catalog key | Source | License | Commercial OK? | Lanes |
|---|---|---|---|---|
| `commercial_*` | `HONMONO_DATA_ROOT/commercial/{scan,photo,digital}` (or `HONMONO_DS_COMMERCIAL`) | Proprietary / CC0 (`scripts/generate_commercial_corpora.py` or licensed packs) | **Yes** | `scan`, `photo`, `digital` |
| `fantasyid` | [`34data/FantasyID-real`](https://huggingface.co/datasets/34data/FantasyID-real) | FantasyID permissive (research & commercial) | **Yes** | `photo`, `scan` |
| `aiforge_doc` | [`Scam-AI/AIForge-Doc-v1`](https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v1) (gated) | `CC BY-NC-SA 4.0` | **No** (research/testnet only) | `scan`, `digital` |
| `aiforge_doc_v2` | [`Scam-AI/AIForge-Doc-v2`](https://huggingface.co/datasets/Scam-AI/AIForge-Doc-v2) (gated) | `CC BY-NC-SA 4.0` | **No** (research/testnet only) | `scan` |
| `realtext_v2` | [`vankey/RealText-V2`](https://huggingface.co/datasets/vankey/RealText-V2) | `CC BY-NC 4.0` | **No** (research/testnet only) | `digital` |
| `tamperflow` | [`kriyam-ai/kriyam-tamperflow`](https://huggingface.co/datasets/kriyam-ai/kriyam-tamperflow) | `CC BY-NC 4.0` | **No** (research/testnet only) | `scan` |
| `doc_protocol` | [`Jason37437/Doc-Protocol-Data`](https://huggingface.co/datasets/Jason37437/Doc-Protocol-Data) | `other` (T-SROIE, OSTF, TPIC-13, RTM) | **No** (research/testnet only) | `scan`, `photo`, `digital` |

To generate a commercially clean baseline for all three lanes (with pixel-accurate forgery masks):

```bash
python scripts/generate_commercial_corpora.py --root "$HONMONO_DATA_ROOT" --per-class 64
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
