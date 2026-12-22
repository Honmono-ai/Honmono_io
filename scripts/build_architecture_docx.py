#!/usr/bin/env python3
"""Build docs/Honmono_Subnet_Architecture.docx with accurate DT 1.5.0 diagrams (V11)."""

from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from docx.shared import Inches, Pt, RGBColor
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "docx-assets"
OUT = ROOT / "docs" / "Honmono_Subnet_Architecture.docx"

NAVY = (28, 48, 72)
TEAL = (32, 110, 120)
CHAR = (45, 45, 48)
CREAM = (247, 245, 241)
WHITE = (255, 255, 255)
ACCENT = (196, 92, 48)
SLATE = (92, 108, 124)


def _font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf"
        if bold
        else "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/Library/Fonts/Arial.ttf",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def _box(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int, int, int],
    fill: tuple[int, int, int],
    title: str,
    lines: list[str],
    *,
    title_font: ImageFont.ImageFont,
    body_font: ImageFont.ImageFont,
) -> None:
    x0, y0, x1, y1 = xy
    draw.rounded_rectangle(xy, radius=14, fill=fill, outline=NAVY, width=2)
    draw.text((x0 + 16, y0 + 12), title, fill=WHITE, font=title_font)
    yy = y0 + 46
    for line in lines:
        draw.text((x0 + 16, yy), line, fill=WHITE, font=body_font)
        yy += 22


def _arrow(draw: ImageDraw.ImageDraw, a: tuple[int, int], b: tuple[int, int]) -> None:
    draw.line([a, b], fill=CHAR, width=3)
    x, y = b
    if abs(b[0] - a[0]) >= abs(b[1] - a[1]):
        if b[0] >= a[0]:
            draw.polygon([(x, y), (x - 10, y - 6), (x - 10, y + 6)], fill=CHAR)
        else:
            draw.polygon([(x, y), (x + 10, y - 6), (x + 10, y + 6)], fill=CHAR)
    elif b[1] >= a[1]:
        draw.polygon([(x, y), (x - 6, y - 10), (x + 6, y - 10)], fill=CHAR)
    else:
        draw.polygon([(x, y), (x - 6, y + 10), (x + 6, y + 10)], fill=CHAR)


def draw_arch_overview(path: Path) -> None:
    """Figure 1 — Two loops: commit-reveal DT (miner-hosted repos + validator-local holdout) & serving."""
    w, h = 1540, 820
    img = Image.new("RGB", (w, h), CREAM)
    draw = ImageDraw.Draw(img)
    title_f = _font(30, bold=True)
    sub_f = _font(18, bold=True)
    box_t = _font(19, bold=True)
    box_b = _font(15)

    draw.text((40, 24), "Honmono Architecture — Two Loops (Mechanism 1.5.0-dt)", fill=NAVY, font=title_f)
    draw.text(
        (40, 62),
        "Loop A: Commit–reveal distributed training   ·   Loop B: Customer serving via published θ",
        fill=TEAL,
        font=sub_f,
    )

    # Loop A row
    _box(
        draw,
        (40, 120, 380, 370),
        NAVY,
        "Miners (scan / photo / digital)",
        [
            "Read θ_t from honmonolabo/monodetector",
            "Train locally on UID shard (512 px)",
            "Put phase: commit multi-lane dt2 on chain",
            "(binds model.safetensors + manifest.json)",
            "Reveal phase: upload Δ to miner's own",
            "HONMONO_DT_MINER_HF_REPO",
        ],
        title_font=box_t,
        body_font=box_b,
    )
    _box(
        draw,
        (440, 120, 780, 370),
        SLATE,
        "Miner HF Repos + Bittensor Chain",
        [
            "Chain: 1 slot/hotkey (dt2 all 3 lanes)",
            "Window-scoped & quota-safe cadence",
            "Miner repo hosts Δ bytes after put ends",
            "Validators check size + pin revision",
            "before downloading 2 files only",
        ],
        title_font=box_t,
        body_font=box_b,
    )
    _box(
        draw,
        (840, 120, 1210, 370),
        TEAL,
        "Validators (honmono validator run)",
        [
            "Keep read-only sealed holdout locally",
            "(256 pages @ 512px + separate gate set)",
            "Verify committing hotkey == manifest",
            "Single-pass score + agree on inputs",
            "Merge top-10 rounded scores → θ_{t+1}",
            "Set combined weights once per window",
        ],
        title_font=box_t,
        body_font=box_b,
    )
    _box(
        draw,
        (1260, 120, 1500, 370),
        ACCENT,
        "Published θ Store",
        [
            "honmonolabo/",
            "monodetector",
            "dt/global/{lane}/rN/",
            "Pinned on chain via",
            "multi-lane dg2",
            "(all 3 lanes)",
        ],
        title_font=box_t,
        body_font=box_b,
    )
    _arrow(draw, (380, 245), (440, 245))
    _arrow(draw, (780, 245), (840, 245))
    _arrow(draw, (1210, 245), (1260, 245))

    # Loop B row
    _box(
        draw,
        (140, 470, 520, 720),
        CHAR,
        "Customer Console & API (api.honmono.io)",
        [
            "Users upload scan / photo / digital pages",
            "Stored in R2; queued on Redis Streams",
            "Hosts validator allowlist & round board",
            "Customer pages NEVER enter holdout",
        ],
        title_font=box_t,
        body_font=box_b,
    )
    _box(
        draw,
        (600, 470, 1020, 720),
        NAVY,
        "Serving Workers",
        [
            "Materialize published global θ per lane",
            "hf://honmonolabo/monodetector@<rev>/...",
            "Verify pinned digest before scoring",
            "Return p_fake + forgery mask to History",
        ],
        title_font=box_t,
        body_font=box_b,
    )
    _box(
        draw,
        (1100, 470, 1500, 720),
        TEAL,
        "Bridge: Published Global θ",
        [
            "Only consensus-published globals serve",
            "Independent θ per lane: scan/photo/digital",
            "Regression gate + serving smoke pass",
            "No live miner endpoints or custom model.py",
        ],
        title_font=box_t,
        body_font=box_b,
    )
    _arrow(draw, (520, 595), (600, 595))
    _arrow(draw, (1100, 595), (1020, 595))
    _arrow(draw, (1380, 370), (1380, 470))

    draw.text(
        (40, 765),
        "Holdout stays read-only on validators; miners never write to honmonolabo/monodetector.",
        fill=CHAR,
        font=sub_f,
    )
    img.save(path, quality=92)


def draw_roles(path: Path) -> None:
    """Figure 2 — System roles."""
    w, h = 1500, 780
    img = Image.new("RGB", (w, h), CREAM)
    draw = ImageDraw.Draw(img)
    title_f = _font(30, bold=True)
    box_t = _font(20, bold=True)
    box_b = _font(16)
    small = _font(18, bold=True)
    draw.text((40, 24), "Honmono roles — DT 1.5.0-dt", fill=NAVY, font=title_f)
    draw.text((40, 64), "Testnet netuid 737  ·  Mainnet netuid 140", fill=TEAL, font=small)

    _box(
        draw,
        (40, 120, 360, 355),
        NAVY,
        "Miner",
        [
            "Register on 737 / 140",
            "Sync θ from HF (read-only)",
            "Train shard at 512 px",
            "Commit multi-lane dt2",
            "Reveal Δ to own HF repo",
        ],
        title_font=box_t,
        body_font=box_b,
    )
    _box(
        draw,
        (420, 120, 740, 355),
        TEAL,
        "Validator",
        [
            "One `honmono validator run`",
            "Pull pinned reveals + allowlist",
            "Score sealed holdout (1-pass)",
            "Agree on inputs + rounded scores",
            "Publish θ + dg2; set_weights 1×",
        ],
        title_font=box_t,
        body_font=box_b,
    )
    _box(
        draw,
        (800, 120, 1120, 355),
        CHAR,
        "Hugging Face",
        [
            "honmonolabo/monodetector:",
            "  published θ (read-only for vals)",
            "Miner own HF repos:",
            "  revealed Δ + manifest.json",
            "Pinned revisions + size caps",
        ],
        title_font=box_t,
        body_font=box_b,
    )
    _box(
        draw,
        (1180, 120, 1460, 355),
        ACCENT,
        "Chain",
        [
            "Metagraph & stake",
            "dt2 (all lanes) / dg2 (all lanes)",
            "Combined weights (1/3 / lane)",
            "Burn unpublished thirds",
            "Netuid 737 or 140",
        ],
        title_font=box_t,
        body_font=box_b,
    )
    _box(
        draw,
        (220, 430, 700, 700),
        NAVY,
        "API + ops",
        [
            "api.honmono.io",
            "Signed receipt relay (D12)",
            "Allowlist export (fail-closed gate)",
            "DT round ingest + leaderboard",
            "Customer jobs never hit holdout",
        ],
        title_font=box_t,
        body_font=box_b,
    )
    _box(
        draw,
        (780, 430, 1280, 700),
        TEAL,
        "Serving workers",
        [
            "Claim Redis Streams jobs",
            "Materialize serving global θ",
            "hf://honmonolabo/monodetector@…",
            "Return p_fake + mask to History",
            "Scale with more workers",
        ],
        title_font=box_t,
        body_font=box_b,
    )
    _arrow(draw, (360, 235), (420, 235))
    _arrow(draw, (740, 235), (800, 235))
    _arrow(draw, (1120, 235), (1180, 235))
    img.save(path, quality=92)


def draw_window_timeline(path: Path) -> None:
    """Figure 3 — Four-phase 360-block commit-reveal window timeline."""
    w, h = 1540, 640
    img = Image.new("RGB", (w, h), CREAM)
    draw = ImageDraw.Draw(img)
    title_f = _font(30, bold=True)
    sub_f = _font(18, bold=True)
    box_t = _font(19, bold=True)
    box_b = _font(15)

    draw.text((40, 24), "360-Block Window Timeline (~72 Minutes)", fill=NAVY, font=title_f)
    draw.text(
        (40, 62),
        "Four phases: update (0–59) → put (60–239) → reveal (240–299) → score (300–359)",
        fill=TEAL,
        font=sub_f,
    )

    phases = [
        (
            "1. Update (0–59)",
            NAVY,
            [
                "~12 minutes (60 blocks)",
                "Read owner dg2 on chain",
                "Pull pinned θ_t per lane",
                "from honmonolabo/monodetector",
                "Rebase local weights",
            ],
        ),
        (
            "2. Put (60–239)",
            TEAL,
            [
                "~36 minutes (180 blocks)",
                "Miners train at 512 px",
                "Hash weights + manifest",
                "Commit window-scoped dt2",
                "(all lanes, quota-safe rate)",
            ],
        ),
        (
            "3. Reveal (240–299)",
            SLATE,
            [
                "~12 minutes (60 blocks)",
                "Put phase closed on chain",
                "Miners upload Δ bytes to",
                "HONMONO_DT_MINER_HF_REPO",
                "Prevents mid-put copying",
            ],
        ),
        (
            "4. Score (300–359)",
            ACCENT,
            [
                "~12 minutes (60 blocks)",
                "Validators score once/window",
                "Agree on update set + scores",
                "Merge top-10 → publish θ_{t+1}",
                "Pin dg2; set_weights 1×",
            ],
        ),
    ]
    bw, bh = 340, 340
    gap = 30
    for idx, (title, color, lines) in enumerate(phases):
        x0 = 40 + idx * (bw + gap)
        _box(draw, (x0, 130, x0 + bw, 130 + bh), color, title, lines, title_font=box_t, body_font=box_b)
        if idx < len(phases) - 1:
            _arrow(draw, (x0 + bw, 300), (x0 + bw + gap, 300))

    draw.text(
        (40, 520),
        "Pending consensus polls reuse the cached window score without re-scoring or re-slashing peers.",
        fill=CHAR,
        font=sub_f,
    )
    draw.text(
        (40, 555),
        (
            "Combined weights are submitted once every lane finishes: "
            "published lanes earn 1/3 each; unpublished lanes burn 1/3."
        ),
        fill=CHAR,
        font=sub_f,
    )
    img.save(path, quality=92)


def draw_rewards(path: Path) -> None:
    """Figure 4 — Scoring, admission funnel, and 1/3-per-lane chain weights."""
    w, h = 1540, 760
    img = Image.new("RGB", (w, h), CREAM)
    draw = ImageDraw.Draw(img)
    title_f = _font(30, bold=True)
    sub_f = _font(18, bold=True)
    box_t = _font(19, bold=True)
    box_b = _font(15)

    draw.text((40, 24), "Reward Mechanism & Admission Funnel", fill=NAVY, font=title_f)
    draw.text(
        (40, 62),
        "Three independent lanes: scan · photo · digital (each earns 1/3 of combined weight when published)",
        fill=TEAL,
        font=sub_f,
    )

    _box(
        draw,
        (40, 120, 460, 410),
        NAVY,
        "1. Verify & Filter",
        [
            "In-time dt2 for this window & round",
            "Committing hotkey == manifest.hotkey",
            "Combined digest(weights + manifest)",
            "Sync gate: manifest.global_digest == θ_t",
            "Registered on metagraph + admin allowed",
            "Anti-copy: cos < 0.90 + subspace < 0.92",
            "Anti-Sybil: 1 hotkey/coldkey (best wins)",
        ],
        title_font=box_t,
        body_font=box_b,
    )
    _box(
        draw,
        (520, 120, 1020, 410),
        TEAL,
        "2. Blended Holdout Score (1-Pass)",
        [
            "Δ = θ_local − θ_t   (step forward: θ_t + β·Δ)",
            "LossScore = L(θ_t, D) − L(θ_t + β·Δ, D)",
            "Score = LossScore + 0.5·ΔMCC + 0.25·Δmask",
            "Any ΔMCC < 0 caps positive LossScore at 0",
            "Parent θ_t evaluated ONCE per window",
            "Loss-only PoC acts as soft weight [0.25, 1.0]",
            "Non-finite tensors/scores rejected",
        ],
        title_font=box_t,
        body_font=box_b,
    )
    _box(
        draw,
        (1080, 120, 1500, 410),
        ACCENT,
        "3. Consensus, Merge & Payout",
        [
            "Validators agree on update set +",
            "rounded scores (4 decimals) via quorum",
            "Top 10 positive scores enter Gauntlet",
            "OpenSkill + binary_ma + soft PoC weight",
            "Power-normalized shares → merge θ_{t+1}",
            "Separate gate set checks ΔMCC ≥ −0.05",
            "Unpublished lanes burn their 1/3 share",
        ],
        title_font=box_t,
        body_font=box_b,
    )
    _arrow(draw, (460, 265), (520, 265))
    _arrow(draw, (1020, 265), (1080, 265))

    _box(
        draw,
        (40, 470, 1500, 680),
        CHAR,
        "Combined Weight Vector (honmono validator run — submitted ONCE per finalized window)",
        [
            "Lane weight split:  scan (1/3)  +  photo (1/3)  +  digital (1/3)  =  1.0",
            (
                "• Published lane → miner Gauntlet shares scaled by 1/3.  "
                "• Unpublished / rejected / diverged lane → 1/3 burned (__burn__)."
            ),
            (
                "• Multi-lane miner with dt2 can be paid on every lane it improves.  "
                "• Background Keeper retries refused newest vectors and refreshes each epoch."
            ),
        ],
        title_font=box_t,
        body_font=box_b,
    )
    img.save(path, quality=92)


def draw_antigaming(path: Path) -> None:
    """Figure 5 — Security & anti-gaming controls."""
    w, h = 1500, 820
    img = Image.new("RGB", (w, h), CREAM)
    draw = ImageDraw.Draw(img)
    title_f = _font(30, bold=True)
    box_t = _font(18, bold=True)
    box_b = _font(15)
    small = _font(18, bold=True)
    draw.text((40, 24), "Security & anti-gaming (DT 1.5.0-dt)", fill=NAVY, font=title_f)
    draw.text((40, 64), "Commit-reveal · identity binding · input-agreement consensus", fill=TEAL, font=small)

    items = [
        (
            "Identity & Commit Binding",
            [
                "dt2 binds weights + manifest digest",
                "Committing hotkey == manifest.hotkey",
                "Spoofed manifests dropped, never slash rival",
                "Window-scoped dt2 + multi-lane dg2",
            ],
        ),
        (
            "Anti-Sybil & Anti-Copy",
            [
                "1 paying hotkey/coldkey (best score wins)",
                "Commit–reveal hides Δ during put phase",
                "Cosine ≥ 0.95 projection gate drops clones",
                "Prior stalled-round sketches reject replays",
            ],
        ),
        (
            "Bounded Downloads",
            [
                "Pre-download size & metadata check",
                "Allowlist: model.safetensors + manifest.json",
                "Commit revision pinned on HF pull",
                "Rejects non-finite tensors on load",
            ],
        ),
        (
            "Sealed Holdout & Gate",
            [
                "256 pages @ 512 px + masks, read-only",
                "Separate rotated gate split (ΔMCC ≥ −0.05)",
                "Per-validator private secret + hotkey seed",
                "Never copied to miner hosts",
            ],
        ),
        (
            "Eligibility & Slashing",
            [
                "Metagraph registration + admin allowlist",
                "Fail-closed if API unreachable (0 merge)",
                "Window scored & slashed ONCE (no poll drift)",
                "Empty parent digest fails sync gate",
            ],
        ),
        (
            "Input-Agreement Consensus",
            [
                "Signed receipts from permitted validators",
                "Agree on update set + rounded scores",
                "Agreeing stake majority + count quorum",
                "Wait on arrival order until quorum/deadline",
            ],
        ),
    ]
    cols = 3
    bw, bh = 440, 230
    gap = 30
    for i, (title, lines) in enumerate(items):
        col, row = i % cols, i // cols
        x0 = 40 + col * (bw + gap)
        y0 = 110 + row * (bh + gap)
        _box(
            draw,
            (x0, y0, x0 + bw, y0 + bh),
            NAVY if row == 0 else TEAL,
            title,
            lines,
            title_font=box_t,
            body_font=box_b,
        )
    draw.text(
        (40, 760),
        "Testnet netuid 737  ·  Mainnet netuid 140  ·  HF: honmonolabo/monodetector",
        fill=CHAR,
        font=small,
    )
    img.save(path, quality=92)


def set_run_font(run, *, size: int = 11, bold: bool = False, color: RGBColor | None = None) -> None:
    run.font.name = "Calibri"
    run._element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
    run.font.size = Pt(size)
    run.bold = bold
    if color is not None:
        run.font.color.rgb = color


def add_heading(doc: Document, text: str, level: int = 1) -> None:
    p = doc.add_heading(text, level=level)
    for run in p.runs:
        set_run_font(run, size=18 if level == 1 else 14, bold=True, color=RGBColor(28, 48, 72))


def add_para(doc: Document, text: str, *, bold: bool = False, size: int = 11) -> None:
    p = doc.add_paragraph()
    run = p.add_run(text)
    set_run_font(run, size=size, bold=bold)
    p.paragraph_format.space_after = Pt(8)


def add_bullets(doc: Document, items: list[str]) -> None:
    for item in items:
        p = doc.add_paragraph(style="List Bullet")
        run = p.add_run(item)
        set_run_font(run, size=11)


def add_table(doc: Document, headers: list[str], rows: list[list[str]]) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.style = "Table Grid"
    for i, h in enumerate(headers):
        cell = table.rows[0].cells[i]
        cell.text = h
        for p in cell.paragraphs:
            for run in p.runs:
                set_run_font(run, size=10, bold=True)
    for r, row in enumerate(rows):
        for c, val in enumerate(row):
            cell = table.rows[r + 1].cells[c]
            cell.text = val
            for p in cell.paragraphs:
                for run in p.runs:
                    set_run_font(run, size=10)
    doc.add_paragraph()


def add_image(doc: Document, path: Path, *, width: float = 6.5, caption: str = "") -> None:
    if not path.exists():
        add_para(doc, f"[Missing diagram: {path.name}]", bold=True)
        return
    doc.add_picture(str(path), width=Inches(width))
    last = doc.paragraphs[-1]
    last.alignment = WD_ALIGN_PARAGRAPH.CENTER
    if caption:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(caption)
        set_run_font(run, size=9, bold=False, color=RGBColor(90, 90, 90))


def build() -> Path:
    ASSETS.mkdir(parents=True, exist_ok=True)
    arch_overview = ASSETS / "honmono-arch-overview.jpg"
    roles = ASSETS / "honmono-roles.png"
    timeline = ASSETS / "honmono-window-timeline.jpg"
    rewards = ASSETS / "honmono-rewards.jpg"
    anti = ASSETS / "honmono-antigaming.jpg"

    draw_arch_overview(arch_overview)
    draw_roles(roles)
    draw_window_timeline(timeline)
    draw_rewards(rewards)
    draw_antigaming(anti)

    doc = Document()
    section = doc.sections[0]
    section.top_margin = Inches(0.7)
    section.bottom_margin = Inches(0.7)
    section.left_margin = Inches(0.8)
    section.right_margin = Inches(0.8)

    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run("Honmono Subnet Architecture")
    set_run_font(r, size=26, bold=True, color=RGBColor(28, 48, 72))

    sub = doc.add_paragraph()
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = sub.add_run(
        "Document forgery detection via commit–reveal distributed training\n"
        "Mechanism 1.5.0-dt  ·  Testnet netuid 737  ·  Mainnet netuid 140"
    )
    set_run_font(r, size=12, color=RGBColor(32, 110, 120))

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = meta.add_run(
        "HF: honmonolabo/monodetector (public θ)  ·  API: https://api.honmono.io"
    )
    set_run_font(r, size=10, color=RGBColor(70, 70, 70))

    add_heading(doc, "1. What Honmono is")
    add_para(
        doc,
        "Honmono is a Bittensor subnet that trains one shared document-forgery detector per lane "
        "(scan / photo / digital). Miners submit weight updates (Δ = θ_local − θ) via commit–reveal, "
        "not independent multi-model packages. Validators score revealed updates on a read-only sealed "
        "holdout, reach stake-weighted consensus on the update set and rounded scores, merge the top "
        "contributors into θ_{t+1}, pin all three lanes via dg2, and set combined chain weights once "
        "per window. Customers are served by Honmono API workers using that published global — never "
        "by calling a miner machine live.",
    )
    add_table(
        doc,
        ["Network", "HONMONO_NETWORK", "Netuid", "btcli"],
        [
            ["Testnet", "test", "737", "btcli … --subtensor.network test"],
            ["Mainnet (Finney)", "finney", "140", "btcli … --subtensor.network finney"],
        ],
    )
    add_bullets(
        doc,
        [
            "HARD CAPS: one Δ / hotkey / lane / window · top 10 paid & merged · fixed doc_forensic.",
            (
                "Canonical θ store (read-only for miners/validators): "
                "https://huggingface.co/honmonolabo/monodetector (dt/global/{lane}/rN/)."
            ),
            (
                "Miner-hosted update repo: each miner sets HONMONO_DT_MINER_HF_REPO (≤46 chars) "
                "and HONMONO_DT_MINER_HF_TOKEN."
            ),
            "Switch network: ./scripts/set_network.sh test|main",
        ],
    )

    add_heading(doc, "2. Architecture — two loops")
    add_para(
        doc,
        "Loop A is commit–reveal distributed training (subnet truth). Loop B is customer detection. "
        "They meet only at the consensus-published global θ per lane. The sealed holdout stays "
        "read-only on validators; miners never write to honmonolabo/monodetector.",
    )
    add_image(
        doc,
        arch_overview,
        width=6.6,
        caption="Figure 1 — Commit–reveal distributed training loop + customer serving loop.",
    )
    add_image(
        doc,
        roles,
        width=6.6,
        caption="Figure 2 — Roles: miner, validator, Hugging Face repos, chain, API, serving workers.",
    )

    add_heading(doc, "3. How miners work")
    add_para(
        doc,
        "Product path is commit–reveal DT. Miners improve the shared doc_forensic backbone; "
        "they do not ship custom model.py and must never write to the owner HF repo.",
    )
    add_heading(doc, "Requirements to start", level=2)
    add_bullets(
        doc,
        [
            "Wallet registered on netuid 737 (test) or 140 (main).",
            "Python ≥3.10; pip install -e '.[chain,torch]'.",
            "HONMONO_DT_HF_REPO=honmonolabo/monodetector (read-only for syncing published θ).",
            (
                "HONMONO_DT_MINER_HF_REPO (≤46 chars so 3-lane dt2 fits in 128 B) + "
                "HONMONO_DT_MINER_HF_TOKEN: the miner's own HF model repo and write token."
            ),
            "Local data shard / corpora (HONMONO_DATA_ROOT; honmono dt datasets-pull).",
            (
                "Scan and photo can train on commercial packs or FantasyID (open Idiap split). "
                "Digital uses commercial/digital (or RealText-V2 / Doc-Protocol / AIForge on testnet)."
            ),
            (
                "On a small disk (testnet): honmono dt datasets-pull --allow-noncommercial "
                "--smoke --names realtext_v2 mounts forged part000 + pristine part002."
            ),
            "The admin must allow the hotkey before it can be paid.",
            "CPU works for starter/doc_forensic; optional HONMONO_DT_DEVICE=cuda.",
        ],
    )
    add_heading(doc, "Four-phase commit–reveal run loop", level=2)
    add_bullets(
        doc,
        [
            (
                "Phase 1 — Update (blocks 0–59): read the owner's multi-lane dg2 on chain "
                "(or cryptographically verified GET /v1/dt/globals under Option 1) and rebase onto θ_t."
            ),
            (
                "Phase 2 — Put (blocks 60–239): train locally at 512 px on your UID shard and "
                "compute a combined SHA-256 over model.safetensors + canonical manifest.json."
            ),
            (
                "On-chain commitment (dt2): one 128-byte slot packs all active lanes (scan, photo, "
                "digital), window index, and miner repo (≤46 chars), flushed at a quota-safe "
                "cadence (every 30 blocks + final 15 blocks, ≤21 commits/window vs 31 quota)."
            ),
            (
                "Phase 3 — Reveal (blocks 240–299): once the put deadline closes, upload the "
                "committed model.safetensors and manifest.json to HONMONO_DT_MINER_HF_REPO."
            ),
            "Phase 4 — Score (blocks 300–359): validators pull pinned reveals, score, merge, and pay.",
            (
                "CLI: honmono dt miner-live --root ./dt-store --lane all "
                "(or --lane scan for a single lane)."
            ),
        ],
    )
    add_para(
        doc,
        "Lanes: scan (flat scans/photocopies), photo (phone/ID), digital (PDF/born-digital). "
        "Each lane keeps its own published θ. Because dt2 packs all three lanes into a single "
        "on-chain commitment record, a miner training all three lanes is visible and scored on "
        "every lane it improves.",
    )
    add_para(
        doc,
        "The digital miner trains only after honmono dt datasets --lane digital reports a positive "
        "sample count. The repository (MIT licensed) does not bundle training images. On mainnet "
        "(netuid 140) or whenever HONMONO_DT_COMMERCIAL_ONLY=1, non-commercial packs (CC BY-NC / "
        "CC BY-NC-SA / mixed academic) are automatically excluded from training and datasets-pull; "
        "miners use commercially cleared corpora under HONMONO_DATA_ROOT/commercial/{scan,photo,digital} "
        "(or scripts/generate_commercial_corpora.py) and locally mounted official Idiap Zenodo "
        "FantasyID open splits — unpinned third-party HF mirrors are excluded (D13).",
    )

    add_heading(doc, "4. How validators work")
    add_bullets(
        doc,
        [
            "Register with a validator permit on 737 or 140; set HONMONO_NETWORK + HONMONO_NETUID.",
            (
                "Read-only HF + Option 1 publisher (D12/F2): validators read honmonolabo/monodetector "
                "read-only (no shared HF write token), relay sr25519-signed receipts via "
                "https://api.honmono.io with their own HONMONO_VALIDATOR_TOKEN, and rotate private "
                "local holdouts (L4). Once active-reporting stake quorum agrees (≥2 validators, "
                ">50% of active reporting stake, and ≥20% total permit stake floor, F3), "
                "honmono/dt/publisher.py merges and uploads θ_{t+1} (run by honmono-api's isolated "
                "dt-publisher container or an owner host) and serves the signed receipts on "
                "GET /v1/dt/globals."
            ),
            (
                "Recommended command: run ONE `honmono validator run --state-dir ./dt-validator-state` "
                "per wallet. It scores scan, photo, and digital, scales each published lane by 1/3, "
                "burns unpublished thirds, submits set_weights once per window, and runs Keeper "
                "(persisting newest vectors even on 100-block refusals so Keeper retries them, F1)."
            ),
            (
                "Single-lane `validator-live` refuses chain weight writes by default on live nets "
                "(V5) unless explicitly opted in; always use `honmono validator run` or `--lane all`."
            ),
            (
                "Score phase (blocks 300–359): verify θ_t (including matching any local pending "
                "merge within 1e-4, F2), rotate private holdout/gate, pull size-bounded pinned "
                "commits (within 1.25× parent size), score once per window (4.8× fewer forwards "
                "total), reconcile synced top-10 (F4: exact same top-10 for merge and pay), pass "
                "gate + smoke test, prune old rounds, and set combined weights."
            ),
            "Mount HONMONO_DATA_ROOT on validators for active Proof of Compute (else 0.25 floor).",
            "Readiness: honmono dt doctor --live  and  honmono chain doctor …",
        ],
    )
    add_image(
        doc,
        timeline,
        width=6.6,
        caption=(
            "Figure 3 — Four-phase 360-block DT window: "
            "update → put (dt2) → reveal → score/merge/set_weights."
        ),
    )

    add_heading(doc, "5. Reward mechanism")
    add_para(
        doc,
        "With Δ = θ_local − θ, validators step forward to θ + β·Δ (default β = 0.25) and compute "
        "the blended score on the sealed 256-image 512 px holdout D in a single forward pass per "
        "update (reusing parent θ metrics evaluated once per window):\n"
        "  LossScore(Δ) = L(θ, D) − L(θ + β·Δ, D)\n"
        "  Score(Δ) = LossScore(Δ) + 0.5 · ΔMCC + 0.25 · ΔMaskLoss\n"
        "The MCC and mask terms are always enabled. Any drop in MCC (ΔMCC < 0) caps a positive "
        "LossScore at 0 so a paid merge cannot quietly degrade detection. Non-positive scores are "
        "dropped. Proof of compute evaluates loss-only improvement on assigned vs random real shards "
        "at training resolution (512 px, 16 images) and acts as a soft multiplier in [0.25, 1.0] "
        "(not a cliff gate; never silently fabricates synthetic shards in live mode). Only the "
        "top 10 admitted updates enter Gauntlet payout and merge (HONMONO_DT_PAID_TOP=10), weighted "
        "by OpenSkill-lite ordinal, binary_ma, sync_score, and soft PoC, then power-normalized. "
        "A separate rotated gate split rejects any merged candidate whose MCC drops by more than 0.05.",
    )
    add_image(
        doc,
        rewards,
        width=6.6,
        caption=(
            "Figure 4 — Verification funnel → blended 1-pass score → "
            "top-10 Gauntlet → 1/3 per published lane."
        ),
    )
    add_table(
        doc,
        ["Rule / Cap", "Enforced Behavior"],
        [
            ["Architecture", "Fixed Honmono doc_forensic backbone — no custom model.py"],
            ["Updates", "One Δ per hotkey per lane per window; dt2 packs all 3 lanes in 1 slot"],
            [
                "Paid / merged",
                "Exact same synced top-10 Gauntlet winners merged (no trim drop) and paid (F4)",
            ],
            ["Anti-Sybil", "One paying hotkey per coldkey per lane (best score wins)"],
            ["Commit tags", "dt2 multi-lane (repo ≤46 chars) · dg2 multi-lane global pin"],
            ["Lane weight split", "1/3 per published lane; unpublished or diverged lanes burn 1/3"],
        ],
    )

    add_heading(doc, "6. Security & anti-gaming")
    add_image(
        doc,
        anti,
        width=6.6,
        caption=(
            "Figure 5 — Identity binding, subspace anti-copy, bounded downloads, "
            "sealed holdout, verifiable quorum."
        ),
    )
    add_bullets(
        doc,
        [
            (
                "Identity & manifest binding: dt2 digest covers model.safetensors + canonical "
                "manifest.json. Scoring, slashing, merging, and receipts key strictly by "
                "committing hotkey; spoofed manifests are rejected without slashing rivals."
            ),
            (
                "Verifiable input-agreement consensus (V2/F2/F3/G2/H1/H3/I2): live chains strictly "
                "require sr25519 signatures over a canonical SHA-256 of the entire receipt "
                "(including mechanism=1.5.0-dt, round, window, proposer, parent_digest, "
                "next_digest, merge_digest, used, update_digests, scores, raw_scores, "
                "available_updates, update_repos), and merge_digest is recomputed on receipt. "
                "Merges accumulate in float64 before a single float32 cast (making cross-CPU "
                "splits rare); for any remaining split, validators download the API's candidate "
                "θ into a temp store, compare it against their local pending merge within 1e-4, "
                "and sign a dg-pin attestation. Quorum uses active-reporting permit stake with a "
                "20% total-permit-stake floor (same 20% floor applies to Option 1 API pins)."
            ),
            (
                "Weight-bound global digest & peer-backed mismatch recovery (H2/H4/I1): "
                "load_global always computes digest_of directly from model.safetensors (treating "
                "global.json digest as a label only). Incomplete re-merges are retried before "
                "deadline and NEVER published or pinned. If a pinned θ diverges from a validator's "
                "local pending merge, strikes are counted per DISTINCT WINDOW (never ticks), and "
                "the local pending merge is dropped ONLY after 3 distinct windows AND ONLY when "
                "other permit validators independently form a quorum backing that digest (logged "
                "in the tick result and Prometheus); otherwise the validator keeps refusing and "
                "burning that lane's third."
            ),
            (
                "Anti-copy (V9): commit–reveal hides updates during put; dt2 is window-scoped; "
                "pairwise cosine ≥ 0.90 blocks noisy copies and subspace projection ≥ 0.965 "
                "across stalled-round sketches blocks exact and noisy linear blends (up to ~25% "
                "noise) without false-positiving correlated honest updates (env-tunable after "
                "live calibration)."
            ),
            (
                "Bounded downloads & pruning (V10): pull_update_from_repo pins the HF revision, "
                "checks sizes against ≤1.25× parent weights before downloading only "
                "model.safetensors + manifest.json, and prunes old rounds automatically."
            ),
            (
                "Fail-closed allowlist & bounded retries (L1/F1/G3): unreachable API with no cache "
                "locks rewards; chain read failures retry cleanly; missing_global retries are "
                "bounded (3 ticks or window deadline) before burning only that lane's third so one "
                "broken lane never stalls the others; on live chains dg2 is announced ONLY after "
                "a real HF upload succeeds (never when upload is skipped or fails); and 100-block "
                "weight rate limits defer cleanly to Keeper with zero retry noise."
            ),
            "Sync check (F4): empty or mismatched manifest.global_digest fails sync before merge/pay.",
            (
                "Per-validator private holdouts (L4): each validator rotates its own private "
                "holdout using its local secret + hotkey; median reconciliation converges via "
                "immutable raw_scores."
            ),
            (
                "Customer uploads never enter training or validator holdouts; serving "
                "materializes only consensus-published globals."
            ),
        ],
    )

    add_heading(doc, "7. How customers are served")
    add_para(
        doc,
        "Users open the console (honmono.io) or call the API with an hm_live_… key. "
        "Each upload names scan, photo, or digital. Jobs are stored in R2, queued on Redis Streams, "
        "and scored by Honmono workers using the published global for that same lane. "
        "A scan page is scored by the scan checkpoint, a photo page by the photo checkpoint, "
        "and a digital page or PDF by the digital checkpoint.",
    )
    add_image(
        doc,
        ASSETS / "honmono-customer-serve.jpg",
        width=6.6,
        caption="Figure 6 — Customer path: detect → R2 → queue → materialize θ → p_fake.",
    )
    add_bullets(
        doc,
        [
            "GET /v1/serving shows the package_ref / HF global per lane.",
            "Typical ref: hf://honmonolabo/monodetector@<rev>/dt/global/{lane}/rN",
            "After a DT window: run honmono dt serve-global … and update serving policy.",
        ],
    )

    add_heading(doc, "8. Networks & ops checklist")
    add_table(
        doc,
        ["Item", "Value"],
        [
            ["Testnet netuid", "737 (HONMONO_NETWORK=test)"],
            ["Mainnet netuid", "140 (HONMONO_NETWORK=finney)"],
            ["Public θ HF repo", "honmonolabo/monodetector (read-only for miners)"],
            ["Miner update repo", "HONMONO_DT_MINER_HF_REPO (miner-owned write repo)"],
            ["θ layout", "dt/global/{lane}/rN/{model.safetensors,global.json,digest}"],
            ["Validator command", "honmono validator run --state-dir ./dt-validator-state"],
            ["Miner guide", "docs/README_MINER.md"],
            ["Validator guide", "docs/README_VALIDATOR.md"],
            ["Public site", "https://honmono.io"],
            ["Mechanism", "1.5.0-dt · docs/mechanism.md · docs/distributed_training.md"],
        ],
    )
    add_bullets(
        doc,
        [
            "Owner/ops: bootstrap θ₀ with honmono dt hf-bootstrap when standing up a new lane/round.",
            (
                "Validators: local private HONMONO_DT_HOLDOUT_ROOT + secret, HONMONO_DATA_ROOT "
                "(for active PoC), HONMONO_VALIDATOR_TOKEN, one `honmono validator run` process; "
                "GPU required for full mainnet scale (CPU fits small/testnet subnets)."
            ),
            (
                "Miners: register → set HONMONO_DT_MINER_HF_REPO (≤46 chars) → update (0–59) "
                "→ train & commit dt2 (60–239) → reveal (240–299)."
            ),
            (
                "Mainnet readiness: ≥2 validators, MERGE_QUORUM=2, 20% reporting-stake floor, "
                "HONMONO_DT_COMMERCIAL_ONLY=1 (default on netuid 140), doctor green."
            ),
        ],
    )

    add_heading(doc, "9. Glossary")
    add_table(
        doc,
        ["Term", "Meaning"],
        [
            ["θ / global", "Shared detector checkpoint for a lane"],
            ["Δ / update", "Weight delta θ_local − θ a miner commits and reveals in a window"],
            ["dt2 / dt1", "Multi-lane window-scoped (dt2) or legacy single-lane (dt1) miner commitment"],
            ["dg2 / dg1", "Multi-lane (dg2) or legacy single-lane (dg1) owner global pin on chain"],
            ["Gauntlet", "Holdout scoring + OpenSkill/MA/soft-PoC top-10 payout & merge"],
            ["Lane", "scan | photo | digital"],
            ["Serving global", "Consensus-published θ customers run via API workers"],
        ],
    )

    add_para(
        doc,
        "Repos: Honmono-ai/Honmono_io · honmono-api · honmono-site. Generated for mechanism 1.5.0-dt.",
        size=9,
    )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    return OUT


if __name__ == "__main__":
    out = build()
    print(f"wrote {out} ({out.stat().st_size} bytes)")
