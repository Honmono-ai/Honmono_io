# Networks & netuids

| Network | `HONMONO_NETWORK` | `HONMONO_NETUID` | Chain tip |
|---|---|---|---|
| **Testnet** | `test` | **737** | `--subtensor.network test` |
| **Mainnet (Finney)** | `finney` | **140** | `--subtensor.network finney` |

Code defaults `HONMONO_NETUID` to `0` (unset). Always set the pair above before mining or validating.

```bash
# Switch this checkout’s .env
./scripts/set_network.sh test    # → netuid 737
./scripts/set_network.sh main    # → netuid 140
./scripts/set_network.sh status
```

Constants in `honmono.core.constants`: `TESTNET_NETUID = 737`, `MAINNET_NETUID = 140`.

## Eligibility

The admin will allow miners on the target netuid before they can be paid. Point each validator’s `HONMONO_NETUID` at 737 or 140 so the metagraph it reports matches that network.

## Shared θ (Hugging Face)

| | |
|---|---|
| Repo | [`honmonolabo/monodetector`](https://huggingface.co/honmonolabo/monodetector) (**public**) |
| Env | `HONMONO_DT_HF_REPO=honmonolabo/monodetector` |
| Layout | `dt/global/{lane}/r{N}/` |

## Miner contribution — HARD CAPS

> **One Δ per hotkey per lane per put window · top 10 paid · architecture is fixed — not multi-model.**

| Question | Answer |
|---|---|
| How many **architectures** may a miner ship? | **One (fixed)** — Honmono’s canonical detector. No custom `model.py`. |
| How many **updates** per window? | **One Δ (or full θ) per hotkey per lane per put window.** |
| How many get paid / merged? | Top **10** positive scores (`HONMONO_DT_PAID_TOP`). |
| Lanes | `scan` / `photo` / `digital` separately — still one update each per window. |
| Multi-model packages? | **No.** Shared θ only. |

Canonical write-up: [miner_caps.md](miner_caps.md) · start guide: [miner_setup.md](miner_setup.md).
