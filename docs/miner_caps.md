# Miner caps (hard rules)

> **One Δ per hotkey per lane per put window; top 10 paid. Architecture is fixed — not multi-model.**

These are **non-negotiable** for Honmono DT (mechanism **1.3.0**). Mentors: Templar / Gauntlet-style distributed training — **not** a multi-model package contest.

## Hard caps

| Cap | Rule |
|---|---|
| **Architecture** | **Fixed.** One Honmono-owned canonical detector per lane. Miners **must not** ship custom `model.py` or alternate architectures. |
| **Updates** | **One Δ (or full θ) per hotkey per lane per put window.** A second put for the same hotkey/lane/window **overwrites** the first. |
| **Payout / merge** | Only the **top 10** positive Gauntlet scores are **paid and merged** into θ (`HONMONO_DT_PAID_TOP`, default **10**). Everyone else scores 0 share for that window. |
| **Not multi-model** | You do **not** compete with N independent packages. You contribute weight updates against the **shared** global θ. |
| **Anti-Sybil** | **One paying hotkey per coldkey** per window (`HONMONO_DT_ONE_PER_COLDKEY`). |
| **Anti-copy** | Exact/near-identical Δ digests are dropped (cosine ≥ `HONMONO_DT_DUP_COSINE`). |

## What that means in practice

```text
1 hotkey × 1 lane × 1 put window  →  at most 1 admitted update
Up to 3 lanes (scan / photo / digital) → still 1 update each per window
Per window payout                         → at most 10 winners (top positive scores)
```

## Env

| Variable | Default | Meaning |
|---|---|---|
| `HONMONO_DT_PAID_TOP` | `10` | Max miners paid + merged per window |

Code: `honmono/dt/constants.py` (`DT_PAID_TOP`), store path `updates/{lane}/r{round}/{hotkey}` (overwrite), Gauntlet in `honmono/dt/gauntlet.py`.

## Shared θ

Public HF: [`honmonolabo/monodetector`](https://huggingface.co/honmonolabo/monodetector) — set `HONMONO_DT_HF_REPO=honmonolabo/monodetector`.

## Related

- [distributed_training.md](distributed_training.md)
- [mechanism.md](mechanism.md)
- [miner_setup.md](miner_setup.md)
- [networks.md](networks.md)
