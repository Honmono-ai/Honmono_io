# Changelog

## Unreleased

- Rebuild `docs/Honmono_Subnet_Architecture.docx` + diagrams for DT 1.3.0 (miner/validator/rewards/anti-gaming/customer serve; netuids **737** / **140**).
- Canonical public HF DT store: **`honmonolabo/monodetector`** (`HONMONO_DT_HF_REPO`); θ₀ under `dt/global/{lane}/r0/`.
- Docs refreshed for DT-only mining/validating/serving across subnet README + architecture/flow/miner/validator guides.
- Document assigned netuids: **testnet 737**, **mainnet 140**; add `scripts/set_network.sh` and `docs/networks.md`.
- Clarify DT miner capacity: one canonical arch; one Δ per hotkey per lane per put window; Gauntlet top-10.
- Constants expose `TESTNET_NETUID` / `MAINNET_NETUID`.

## 0.2.0

Mechanism 1.1.0. `honmono api` serves one page at a time: the upload is decoded here, and the detector only sees the page array. A model reply larger than a page is refused, a PDF stream that inflates without a bound is dropped, and a non-finite weight never reaches the chain. The sandbox import check matches the package directory itself, not a lookalike path. Validators run models on one CPU thread in float32. The digital lane accepts a PDF and scores a structure vector alongside the page. False alarms scale linearly to zero at 50%. Correctness is max(0, MCC). A copy is an identical lane digest. Naming the forgery family is 10% of the lane. Empty lanes pay miners who scored, not the owner. An exam must mix document types and countries. The scored page count shrinks, the same way on every validator, when the window cannot hold every model.

## 0.1.0: document forgery, mechanism 1.0.0

Honmono is a Bittensor subnet that measures detectors of forged documents. It keeps the competition, sandbox, and payout machinery of a hidden-test subnet and drops image, video, and audio deepfake lanes.

- Three page lanes: `scan`, `photo`, and `digital`. Each is one document image, a forgery probability, and an optional pixel mask of the edited region.
- Damage matches how documents actually travel: JPEG and photocopies on scans, glare and screen recapture on photos, screenshots and chat compression on born-digital pages. Genuine and forged pages are damaged the same way.
- Starter detectors are small residual CNNs with a fixed high-pass front end, one per lane, letterboxed so the whole page stays in frame.
- Netuid is unset (`HONMONO_NETUID`, default 0) until the subnet is registered.
- Chain tags are `ds1` for miner packages and `dc1` for competitions.
