# Mining on Honmono

Product path is **commit–reveal distributed training** (mechanism `1.5.0-dt`). Miners pull the shared global `θ`, train locally, commit a window-scoped multi-lane `dt2` digest on chain, and reveal their weight updates on their own Hugging Face repo. Miners do not ship `model.py`.

Start here: [README_MINER.md](README_MINER.md) · [miner_setup.md](miner_setup.md) · [distributed_training.md](distributed_training.md) · [miner_caps.md](miner_caps.md).

| | |
|---|---|
| Testnet | netuid **737** |
| Mainnet | netuid **140** |
| Canonical `θ` | [`honmonolabo/monodetector`](https://huggingface.co/honmonolabo/monodetector) (read-only) |

## Requirements

- Registered hotkey on the target netuid
- `pip install -e '.[chain,torch]'`
- Read access to `HONMONO_DT_HF_REPO=honmonolabo/monodetector`
- Your own update repo: `HONMONO_DT_MINER_HF_REPO=<you>/<name>` and write token `HONMONO_DT_MINER_HF_TOKEN`
- All required full-size datasets for your chosen lane under `HONMONO_DATA_ROOT` (`HONMONO_DT_COMMERCIAL_ONLY=0` and `HONMONO_DT_REQUIRE_ALL_LANE_DATASETS=1` default on mainnet 140; run `honmono dt datasets-pull --include-large` and `python scripts/generate_commercial_corpora.py --root "$HONMONO_DATA_ROOT"`)
- Admin allowlist approval before your hotkey can be paid

## Loop

1. **Update (0–59):** Sync `θ_t` for your lane(s) from Hugging Face / on-chain `dg2`.
2. **Put (60–239):** Train on your shard at 512 px and flush one combined window-scoped `dt2` commitment covering all trained lanes at a quota-safe interval (`HONMONO_DT_MIN_COMMIT_INTERVAL_BLOCKS=30` + final flush near put deadline).
3. **Reveal (240–299):** Upload the committed `model.safetensors` and `manifest.json` to **your** repo once.
4. **Score (300–359):** Validators score, reach consensus, merge, and publish `θ_{t+1}` + `dg2`; rebase next window.

```bash
./scripts/set_network.sh test
honmono dt miner-live --root ./dt-store --lane all
```

Hard caps: one Δ per hotkey per lane per window · top 10 paid · one paying hotkey per coldkey (best score wins) · fixed `doc_forensic` architecture.
