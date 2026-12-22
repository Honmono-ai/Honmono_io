"""Test set factory v1.

Input folder, per lane (scan, photo, digital)::

    sources/<lane>/real/**/<file>                    genuine pages
    sources/<lane>/fake/<generator>/**/<file>        fully forged pages
    sources/<lane>/partial/<generator>/<name>.<ext>  a local edit, with
        <name>.mask.png   white where the page was edited

plus ``generators.json`` listing, per lane, the forgery families earlier
competitions used (everything else counts as unseen in this one).

What it guarantees:
  * half genuine, half forged; 20% of forgeries from unseen families;
    about 40% of forgeries are partial edits with an exact mask;
  * 70% of genuine pages AND 70% of forgeries are damaged, each by a chain
    drawn from the same distribution without looking at the label;
  * every page re-encoded to PNG, metadata stripped, renamed to a random id;
  * pages capped to the same long edge; per-label mean size written to notes;
  * the secret seed never leaves the owner; only its hash goes in the notes.

A digital source may be a PDF. The factory stores the PDF, a page image,
and a 16-number structure vector. Miner code never parses the PDF. A scan
or a photo is an image. Each source can carry a sidecar ``name.json`` with
``doc_type``, ``country`` and ``language``. A production build refuses a
lane that is one document type or one country.
"""

from __future__ import annotations

import hashlib
import json
import logging
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from honmono.core.constants import (
    DAMAGE_SHARE,
    ITEMS_PER_LANE,
    PARTIAL_SHARE,
    REAL_SHARE,
    UNSEEN_SHARE,
)
from honmono.core.documents import DOC_TYPE_SET, MAX_TYPE_SHARE, MIN_COUNTRIES, MIN_DOC_TYPES
from honmono.core.hashing import sha256_file
from honmono.core.lanes import Lane, spec_for
from honmono.core.testset import (
    ANSWERS_FILE,
    CLEAN,
    DAMAGED,
    FAKE,
    REAL,
    UNSEEN,
    Answer,
    write_answers,
)
from honmono.media.damage import Op, damage_image, sample_chain
from honmono.media.page import rasterize_pdf
from honmono.media.pdfdoc import _MAX_SIDE, document_vector

log = logging.getLogger("honmono.owner.factory")
MASK_SUFFIX = ".mask.png"
USED_PAGES_FILE = "used_pages.json"


class FactoryError(RuntimeError):
    pass


@dataclass(frozen=True, slots=True)
class FactoryConfig:
    competition: int
    seed: str  # secret; keep it off every machine but the owner's
    items: int = ITEMS_PER_LANE
    real_share: float = REAL_SHARE
    unseen_share: float = UNSEEN_SHARE
    partial_share: float = PARTIAL_SHARE
    damage_share: float = DAMAGE_SHARE
    # Same page cap as the API / pdfdoc so exam and serving pages match (N-low).
    max_side: int = _MAX_SIDE
    allow_reuse: bool = False  # small dev sets only
    require_diversity: bool = True
    retain_source_pdf: bool = False  # published exams must not ship raw IDs (M6)


@dataclass(frozen=True, slots=True)
class Source:
    path: Path
    label: int
    generator: str | None = None
    partial: bool = False
    mask: Path | None = None
    doc_type: str = ""
    country: str = ""
    language: str = ""

    @property
    def content_hash(self) -> str:
        return sha256_file(self.path)

    @property
    def pair_key(self) -> str:
        """Stem used to keep matched genuine/edited halves out of one exam (H1)."""
        return self.path.stem.lower()

    @property
    def base_hash(self) -> str:
        """Hash of the genuine page this forgery was edited from, when declared (H1)."""
        meta = _meta(self.path)
        raw = (meta.get("base_hash") or "").strip().lower()
        if raw:
            return raw
        base = (meta.get("base") or "").strip()
        if not base:
            return ""
        path = Path(base)
        if not path.is_file():
            path = self.path.parent / base
        if not path.is_file():
            path = self.path.parent.parent / base
        return sha256_file(path) if path.is_file() else ""


@dataclass(slots=True)
class Planned:
    source: Source
    seen: bool = True
    damaged: bool = False
    in_unseen_slice: bool = False


@dataclass(slots=True)
class LaneBuild:
    lane: Lane
    answers: list[Answer] = field(default_factory=list)
    notes: dict[str, Any] = field(default_factory=dict)


def _media(folder: Path, lane: Lane) -> list[Path]:
    if not folder.is_dir():
        return []
    suffixes = spec_for(lane).media_suffixes
    found = sorted(
        p for p in folder.rglob("*")
        if p.is_file() and p.suffix.lower() in suffixes and not p.name.endswith(MASK_SUFFIX)
    )
    # A PNG sitting next to a PDF of the same name is the raster for that PDF,
    # not a second document.
    pdf_stems = {p.with_suffix("").as_posix() for p in found if p.suffix.lower() == ".pdf"}
    return [p for p in found
            if p.suffix.lower() == ".pdf" or p.with_suffix("").as_posix() not in pdf_stems]


def _meta(path: Path) -> dict[str, str]:
    side = path.with_name(path.stem + ".json")
    if not side.is_file():
        return {}
    try:
        data = json.loads(side.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FactoryError(f"{side} is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise FactoryError(f"{side} must be a JSON object")
    return {str(k): str(v).strip() for k, v in data.items()}


def _source(path: Path, label: int, generator: str | None, partial: bool,
            mask: Path | None) -> Source:
    meta = _meta(path)
    return Source(path, label, generator, partial, mask,
                  meta.get("doc_type", "").lower(),
                  meta.get("country", "").upper(),
                  meta.get("language", "").lower())


def _require_mix(lane: Lane, sources: Sequence[Source]) -> None:
    if not sources:
        return
    missing = [s.path.name for s in sources if not s.doc_type or not s.country or not s.language]
    if missing:
        raise FactoryError(
            f"{lane.value}: {missing[0]} needs a sidecar JSON with doc_type, country "
            f"and language ({len(missing)} file(s) missing it)")
    unknown = sorted({s.doc_type for s in sources if s.doc_type not in DOC_TYPE_SET})
    if unknown:
        raise FactoryError(f"{lane.value}: unknown doc_type {unknown[0]}; "
                           f"known: {', '.join(sorted(DOC_TYPE_SET))}")
    bad_country = [s.path.name for s in sources if len(s.country) != 2 or not s.country.isalpha()]
    if bad_country:
        raise FactoryError(f"{lane.value}: {bad_country[0]} country must be two letters")
    types = [s.doc_type for s in sources]
    countries = {s.country for s in sources}
    distinct = set(types)
    if len(distinct) < MIN_DOC_TYPES:
        raise FactoryError(
            f"{lane.value}: {len(distinct)} document type(s); a lane needs at least "
            f"{MIN_DOC_TYPES} (invoice, statement, passport, ...)")
    if len(countries) < MIN_COUNTRIES:
        raise FactoryError(f"{lane.value}: one country only; a lane needs at least {MIN_COUNTRIES}")
    top = max(types.count(name) for name in distinct) / len(types)
    if top > MAX_TYPE_SHARE:
        raise FactoryError(
            f"{lane.value}: one document type is {top:.0%} of the sources; keep each at or "
            f"under {MAX_TYPE_SHARE:.0%}")


def collect(lane_dir: Path, lane: Lane) -> tuple[list[Source], dict[str, list[Source]]]:
    """(reals, fakes by generator)."""
    reals = [_source(p, REAL, None, False, None) for p in _media(lane_dir / "real", lane)]
    fakes: dict[str, list[Source]] = {}
    for root, partial in ((lane_dir / "fake", False), (lane_dir / "partial", True)):
        if not root.is_dir():
            continue
        for gen_dir in sorted(p for p in root.iterdir() if p.is_dir()):
            for path in _media(gen_dir, lane):
                mask = None
                if partial:
                    mask = path.with_name(path.stem + MASK_SUFFIX)
                    if not mask.is_file() and path.suffix.lower() == ".pdf":
                        mask = path.with_suffix(".png").with_name(path.stem + MASK_SUFFIX)
                    if not mask.is_file():
                        raise FactoryError(f"{path} has no {path.stem}{MASK_SUFFIX}")
                fakes.setdefault(gen_dir.name, []).append(
                    _source(path, FAKE, gen_dir.name, partial, mask))
    return reals, fakes


def _draw(rng: random.Random, pools: dict[str, list[Source]], k: int, reuse: bool,
          what: str) -> list[Source]:
    """k sources spread evenly over generators."""
    if k <= 0:
        return []
    names = [n for n in sorted(pools) if pools[n]]
    if not names:
        raise FactoryError(f"no sources for {what}")
    rng.shuffle(names)
    quota = {n: k // len(names) + (1 if i < k % len(names) else 0) for i, n in enumerate(names)}
    picked: list[Source] = []
    spill = 0
    for name in names:
        pool, want = pools[name], quota[name] + spill
        take = min(want, len(pool))
        picked += rng.sample(pool, take)
        spill = want - take
    if spill:
        everything = [s for n in names for s in pools[n] if s not in picked]
        if len(everything) >= spill:
            picked += rng.sample(everything, spill)
        elif reuse:
            picked += rng.choices([s for n in names for s in pools[n]], k=spill)
        else:
            raise FactoryError(f"{what}: need {k}, have {k - spill}; add sources or allow reuse")
    return picked


def _filter_unused(sources: Sequence[Source], used: set[str], *, allow_reuse: bool) -> list[Source]:
    if allow_reuse or not used:
        return list(sources)
    kept = []
    for source in sources:
        if source.content_hash in used:
            continue
        # A forgery whose base page already appeared in an earlier exam is also refused (H1).
        base = source.base_hash
        if base and base in used:
            continue
        kept.append(source)
    return kept


def _dedupe_pairs(planned: list[Planned], rng: random.Random) -> list[Planned]:
    """Drop one half when the same stem appears as both genuine and forged (H1)."""
    by_key: dict[str, list[Planned]] = {}
    for item in planned:
        by_key.setdefault(item.source.pair_key, []).append(item)
    keep: list[Planned] = []
    for group in by_key.values():
        labels = {p.source.label for p in group}
        if REAL in labels and FAKE in labels:
            # Prefer keeping the forged half so location/unseen still have edits.
            fakes = [p for p in group if p.source.label == FAKE]
            keep.append(rng.choice(fakes))
        else:
            keep.extend(group)
    return keep


def plan(lane: Lane, cfg: FactoryConfig, reals: list[Source], fakes: dict[str, list[Source]],
         seen_generators: Sequence[str], rng: random.Random,
         used_hashes: set[str] | None = None) -> list[Planned]:
    used = used_hashes or set()
    reals = _filter_unused(reals, used, allow_reuse=cfg.allow_reuse)
    fakes = {g: _filter_unused(v, used, allow_reuse=cfg.allow_reuse) for g, v in fakes.items()}
    n_real = round(cfg.items * cfg.real_share)
    n_fake = cfg.items - n_real
    n_unseen = round(n_fake * cfg.unseen_share)
    seen_set = set(seen_generators)

    def split(pool_seen: bool, partial: bool) -> dict[str, list[Source]]:
        return {g: [s for s in v if s.partial == partial] for g, v in fakes.items()
                if (g in seen_set) == pool_seen}

    def available(pools: dict[str, list[Source]]) -> int:
        return sum(len(v) for v in pools.values())

    pools = {(seen, partial): split(seen, partial) for seen in (True, False)
             for partial in (True, False)}
    if n_unseen and not available(pools[False, False]) and not available(pools[False, True]):
        raise FactoryError(f"{lane.value}: no unseen generator in the sources; "
                           "every generator listed in generators.json counts as seen")
    seen_count = n_fake - n_unseen
    wanted = {False: n_unseen, True: seen_count}
    chosen_fakes: list[tuple[Source, bool]] = []
    for seen in (False, True):
        label = "seen" if seen else "unseen"
        partial = round(wanted[seen] * cfg.partial_share) if available(pools[seen, True]) else 0
        if wanted[seen] and not partial:
            log.warning("%s: no %s partial edits in the sources; location gets fewer items",
                        lane.value, label)
        full_pool = pools[seen, False] if available(pools[seen, False]) else pools[seen, True]
        chosen_fakes += [(s, seen) for s in _draw(rng, pools[seen, True], partial,
                                                   cfg.allow_reuse, f"{label} partial edits")]
        chosen_fakes += [(s, seen) for s in _draw(rng, full_pool, wanted[seen] - partial,
                                                   cfg.allow_reuse, f"{label} fakes")]
    if len(reals) < n_real and not cfg.allow_reuse:
        raise FactoryError(f"{lane.value}: need {n_real} real items, have {len(reals)}")
    chosen_reals = (rng.sample(reals, n_real) if len(reals) >= n_real
                    else rng.choices(reals, k=n_real))

    items = [Planned(s) for s in chosen_reals] + [Planned(s, seen=seen) for s, seen in chosen_fakes]
    # One content hash only once per exam.
    seen_hash: set[str] = set()
    unique: list[Planned] = []
    for item in items:
        digest = item.source.content_hash
        if digest in seen_hash and not cfg.allow_reuse:
            continue
        seen_hash.add(digest)
        unique.append(item)
    items = _dedupe_pairs(unique, rng)
    if len(items) < cfg.items // 2 and not cfg.allow_reuse:
        raise FactoryError(
            f"{lane.value}: only {len(items)} unique sources after ledger/pair filters; add pages"
        )
    for label in (REAL, FAKE):
        group = [p for p in items if p.source.label == label]
        if not group:
            continue
        for p in rng.sample(group, min(len(group), round(len(group) * cfg.damage_share))):
            p.damaged = True
    real_items = [p for p in items if p.source.label == REAL]
    if real_items:
        for p in rng.sample(real_items, min(n_unseen, len(real_items))):
            p.in_unseen_slice = True
    rng.shuffle(items)
    return items


def _slices(p: Planned) -> tuple[str, ...]:
    if p.source.label == FAKE and not p.seen:
        return (UNSEEN,)
    base = (DAMAGED,) if p.damaged else (CLEAN,)
    return (*base, UNSEEN) if p.in_unseen_slice else base


def _cap(img: Image.Image, mask: np.ndarray | None, max_side: int):
    scale = max_side / max(img.size)
    if scale >= 1.0:
        return img, mask
    size = (max(1, round(img.width * scale)), max(1, round(img.height * scale)))
    small_mask = None
    if mask is not None:
        small_mask = np.asarray(Image.fromarray(mask.astype(np.uint8) * 255).resize(
            size, Image.Resampling.NEAREST)) > 127
    return img.resize(size, Image.Resampling.LANCZOS), small_mask


def build_lane(lane: Lane, lane_dir: Path, out_root: Path, cfg: FactoryConfig,
               seen_generators: Sequence[str],
               used_hashes: set[str] | None = None) -> LaneBuild:
    rng = random.Random(hashlib.sha256(f"{cfg.seed}|{cfg.competition}|{lane.value}".encode()).digest())
    reals, fakes = collect(lane_dir, lane)
    if cfg.require_diversity:
        _require_mix(lane, reals + [s for group in fakes.values() for s in group])
    planned = plan(lane, cfg, reals, fakes, seen_generators, rng, used_hashes=used_hashes)
    media_dir = out_root / lane.value / "media"
    mask_dir = out_root / lane.value / "masks"
    media_dir.mkdir(parents=True, exist_ok=True)
    build = LaneBuild(lane)
    sizes: dict[int, list[int]] = {REAL: [], FAKE: []}

    for p in planned:
        item_id = f"{rng.getrandbits(64):016x}"
        chain: list[Op] = sample_chain(lane, rng) if p.damaged else []
        src = p.source
        pdf_bytes: bytes | None = None
        if src.path.suffix.lower() == ".pdf":
            # Same raster path as customer uploads (M4) — no sidecar bypass.
            pdf_bytes = src.path.read_bytes()
            img = rasterize_pdf(pdf_bytes, max_side=cfg.max_side)
        else:
            with Image.open(src.path) as opened:
                img = opened.convert("RGB")
        mask = None
        if src.mask is not None:
            with Image.open(src.mask) as opened_mask:
                mask = np.asarray(opened_mask.convert("L")) > 127
            if mask.shape != (img.height, img.width):
                raise FactoryError(f"{src.mask} does not match {src.path} in size")
        img, mask = _cap(img, mask, cfg.max_side)
        if chain:
            img, mask = damage_image(img, mask, chain)
        # Structure after cap/damage, and without absolute size slots (C3).
        vector = document_vector(img, pdf_bytes)
        rel = f"{lane.value}/media/{item_id}.png"
        img.save(out_root / rel, format="PNG")
        struct_rel = f"{lane.value}/media/{item_id}.struct.json"
        (out_root / struct_rel).write_text(
            json.dumps([round(float(v), 6) for v in vector.tolist()]), encoding="utf-8")
        # Do not publish raw source PDFs (passports/IDs) with the exam (M6).
        if pdf_bytes is not None and cfg.retain_source_pdf:
            (out_root / f"{lane.value}/media/{item_id}.pdf").write_bytes(pdf_bytes)
        mask_rel = None
        partial = src.partial
        label = src.label
        generator = src.generator
        if mask is not None:
            if not np.any(mask):
                # The edit was cropped/damaged away. A partial forgery with no
                # surviving edit is now a clean page: mark it genuine so detection
                # is not scored as forged on a page that no longer holds one (N-low/M1).
                if partial:
                    label = REAL
                    generator = None
                partial = False
                mask = None
            else:
                mask_dir.mkdir(parents=True, exist_ok=True)
                mask_rel = f"{lane.value}/masks/{item_id}.png"
                Image.fromarray(mask.astype(np.uint8) * 255).save(out_root / mask_rel)
        sizes[label].append(max(img.size))
        build.answers.append(Answer(
            id=item_id, file=rel, label=label, slices=_slices(p),
            generator=generator, seen=p.seen, partial=partial, mask=mask_rel,
            damage=tuple(op.tag() for op in chain),
        ))

    write_answers(out_root / lane.value / ANSWERS_FILE, build.answers)
    generators = sorted({a.generator for a in build.answers if a.generator})
    edges = {k: round(float(np.mean(v)), 1) for k, v in sizes.items() if v}
    build.notes = {
        "items": len(build.answers),
        "generators": generators,
        "unseen_generators": sorted({a.generator for a in build.answers
                                     if a.generator and not a.seen}),
        "source_hashes": sorted({p.source.content_hash for p in planned}),
        # Forgery → base-page hashes so later rounds cannot reuse either half (H1).
        "base_hashes": {
            p.source.content_hash: p.source.base_hash
            for p in planned if p.source.base_hash
        },
        "leak_check": {"mean_long_edge": edges},
        "doc_types": sorted({p.source.doc_type for p in planned if p.source.doc_type}),
        "countries": sorted({p.source.country for p in planned if p.source.country}),
    }
    if len(edges) == 2 and min(edges.values()) > 0:
        ratio = max(edges.values()) / min(edges.values())
        if ratio > 1.15:
            raise FactoryError(
                f"{lane.value}: mean long edge differs by label ({edges}); refusing leaky exam"
            )
    return build


def _load_used_pages(sources: Path) -> dict[str, list[str]]:
    path = sources / USED_PAGES_FILE
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise FactoryError(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(raw, dict):
        raise FactoryError(f"{path} must be a JSON object")
    return {str(k): [str(h) for h in (v or [])] for k, v in raw.items()}


def build(sources: Path, out_dir: Path, cfg: FactoryConfig,
          lanes: Sequence[Lane] | None = None) -> tuple[Path, dict[str, Any]]:
    """Build ``out_dir/competition-<n>/`` (unsigned). Returns the folder and the notes."""
    registry_path = sources / "generators.json"
    registry = json.loads(registry_path.read_text("utf-8")) if registry_path.is_file() else {}
    used_pages = _load_used_pages(sources)
    root = out_dir / f"competition-{cfg.competition}"
    if root.exists():
        raise FactoryError(f"{root} exists; refusing to overwrite a competition")
    root.mkdir(parents=True)
    notes: dict[str, Any] = {"seed_sha256": hashlib.sha256(cfg.seed.encode()).hexdigest(),
                             "lanes": {}}
    for lane in lanes or [lane for lane in Lane if (sources / lane.value).is_dir()]:
        used = set(used_pages.get(lane.value, []))
        result = build_lane(lane, sources / lane.value, root, cfg, registry.get(lane.value, []),
                            used_hashes=used)
        notes["lanes"][lane.value] = result.notes
        registry[lane.value] = sorted(set(registry.get(lane.value, [])) | set(result.notes["generators"]))
        # Record every source hash and each forgery's base page so later rounds
        # cannot reuse either half (H1).
        used = set(used_pages.get(lane.value, [])) | set(result.notes.get("source_hashes", []))
        used |= {h for h in (result.notes.get("base_hashes") or {}).values() if h}
        used_pages[lane.value] = sorted(used)
    (out_dir / f"generators.after-competition-{cfg.competition}.json").write_text(
        json.dumps(registry, indent=2, sort_keys=True), encoding="utf-8")
    (sources / USED_PAGES_FILE).write_text(
        json.dumps(used_pages, indent=2, sort_keys=True), encoding="utf-8")
    return root, notes
