"""Elevation matching between a reference photo mask and 5 probe renders.

Input contract for caller-supplied probe renders (see ``PROBE_CONTRACT``):
    - Count & order: 5 images at elevations ``(0, 10, 20, 30, 40)`` degrees
      above the horizontal XZ plane (equivalently ``thetas=(0, 0, 0, 0, 0)``,
      ``phis=(0, -10, -20, -30, -40)`` looking toward the origin).
    - Size: square tiles, recommended ``256x256`` pixels (any size >= 32 px
      is accepted; all 5 tiles should share the same camera intrinsics/distance).
    - Background: solid pure white ``#ffffff`` (RGB 255, 255, 255); pixels with
      any channel < ``white_threshold`` (default 250) are treated as foreground.
    - Lighting: neutral, consistent studio lighting across all 5 elevations.
    - Convenience: if the caller's renderer returns a single 1x5 contact strip
      (width ``5 * S + 4 * gap``, height ``S``), use ``split_probe_strip()``.

Credit: silhouette + dark-interior area-normalized elevation matching idea
from the R9 leader team (`forge3d-r9tilt`); clean-room implementation.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import NamedTuple, Sequence, Union

from ._image import ImageLike, RGBImage, load_image
from .mask import PhotoMask


PROBE_ELEVATIONS: tuple[int, ...] = (0, 10, 20, 30, 40)


@dataclass(frozen=True)
class ProbeRenderContract:
    """Formal specification of the 5 probe renders supplied by the caller."""

    elevations: tuple[int, ...] = PROBE_ELEVATIONS
    thetas: tuple[int, ...] = (0, 0, 0, 0, 0)
    phis: tuple[int, ...] = (0, -10, -20, -30, -40)
    tile_size: int = 256
    bg_color: str = "ffffff"
    white_threshold: int = 250
    lighting: str = "neutral"
    gap: int = 0


PROBE_CONTRACT = ProbeRenderContract()


class ElevationFit(NamedTuple):
    """Best-matching probe elevation, silhouette IoU fit, and score gain over 0 deg."""

    elevation: int
    fit: float
    gain: float


class ElevationScore(NamedTuple):
    """Per-elevation matching breakdown."""

    elevation: int
    fit: float
    dark_fit: float
    score: float


@dataclass(frozen=True)
class _CanonicalShape:
    """Area-normalized, centroid-aligned silhouette & dark-interior bitmasks."""

    silhouette: bytearray
    dark: bytearray
    has_dark: bool
    fg_count: int


def split_probe_strip(
    strip: ImageLike,
    *,
    count: int = 5,
    gap: int = 0,
) -> list[RGBImage]:
    """Slice a horizontal 1 x count contact strip into individual RGBImage tiles."""
    if count <= 0:
        raise ValueError(f"count must be positive, got {count}")
    if gap < 0:
        raise ValueError(f"gap must be non-negative, got {gap}")

    img = load_image(strip)
    total_gap = gap * (count - 1)
    usable_w = img.width - total_gap
    if usable_w <= 0 or usable_w % count != 0:
        raise ValueError(
            f"Strip width {img.width} cannot be split evenly into {count} tiles with gap={gap}"
        )
    tile_w = usable_w // count
    tile_h = img.height
    raw = img.data
    row_stride = img.width * 3
    tile_stride = tile_w * 3

    tiles: list[RGBImage] = []
    for i in range(count):
        x0 = i * (tile_w + gap)
        x0_bytes = x0 * 3
        buf = bytearray(tile_w * tile_h * 3)
        dst = 0
        for y in range(tile_h):
            src = y * row_stride + x0_bytes
            buf[dst : dst + tile_stride] = raw[src : src + tile_stride]
            dst += tile_stride
        tiles.append(RGBImage(width=tile_w, height=tile_h, data=bytes(buf)))
    return tiles


def _coerce_photo_mask(
    mask_input: Union[PhotoMask, Sequence[Sequence[bool | int]], None],
) -> tuple[int, int, bytes, bytes | None] | None:
    """Normalize a PhotoMask or 2D boolean grid into (width, height, mask_bytes, luma_or_none)."""
    if mask_input is None:
        return None
    if isinstance(mask_input, PhotoMask):
        if not mask_input.valid:
            return None
        return (mask_input.width, mask_input.height, mask_input.mask, mask_input.luma)

    # Support plain 2D sequence of bools/ints (silhouette-only fallback)
    rows = list(mask_input)
    if not rows:
        return None
    h = len(rows)
    w = len(rows[0])
    if w == 0:
        return None
    flat = bytearray(w * h)
    idx = 0
    for row in rows:
        if len(row) != w:
            raise ValueError("2D mask rows must all have the same width")
        for val in row:
            flat[idx] = 1 if val else 0
            idx += 1
    return (w, h, bytes(flat), None)


def _render_foreground_mask(
    img: RGBImage,
    white_threshold: int,
) -> tuple[bytes, bytes]:
    """Extract non-white foreground mask and luminance from a white-background probe render."""
    w, h, raw = img.width, img.height, img.data
    n_px = w * h
    fg = bytearray(n_px)
    luma = bytearray(n_px)
    thr = white_threshold
    idx = 0
    for p in range(n_px):
        r = raw[idx]
        g = raw[idx + 1]
        b = raw[idx + 2]
        idx += 3
        if r < thr or g < thr or b < thr:
            fg[p] = 1
        luma[p] = (77 * r + 150 * g + 29 * b + 128) >> 8
    return bytes(fg), bytes(luma)


def _canonicalize(
    width: int,
    height: int,
    mask: bytes,
    luma: bytes | None,
    *,
    grid_size: int = 128,
    target_area: float = 0.18,
) -> _CanonicalShape | None:
    """Resample mask (and dark-interior mask) onto an area-normalized centroid grid."""
    n_px = width * height
    fg_count = 0
    sum_x = 0.0
    sum_y = 0.0
    hist = [0] * 256 if luma is not None else None

    for y in range(height):
        row_off = y * width
        for x in range(width):
            p = row_off + x
            if mask[p]:
                fg_count += 1
                sum_x += x
                sum_y += y
                if hist is not None and luma is not None:
                    hist[luma[p]] += 1

    if fg_count == 0:
        return None

    cx = sum_x / fg_count
    cy = sum_y / fg_count
    step = math.sqrt(fg_count / (target_area * grid_size * grid_size))

    # Median foreground luminance via 256-bin histogram (O(256))
    med_luma = -1
    if hist is not None:
        half = fg_count // 2
        acc = 0
        for level in range(256):
            acc += hist[level]
            if acc > half:
                med_luma = level
                break

    half_g = 0.5 * (grid_size - 1)
    xs = [round(cx + (gx - half_g) * step) for gx in range(grid_size)]
    ys = [round(cy + (gy - half_g) * step) for gy in range(grid_size)]

    sil = bytearray(grid_size * grid_size)
    dark = bytearray(grid_size * grid_size)
    has_dark = luma is not None and med_luma >= 0
    dark_count = 0

    for gy in range(grid_size):
        sy = ys[gy]
        if sy < 0 or sy >= height:
            continue
        src_row = sy * width
        dst_row = gy * grid_size
        for gx in range(grid_size):
            sx = xs[gx]
            if sx < 0 or sx >= width:
                continue
            sp = src_row + sx
            if mask[sp]:
                dp = dst_row + gx
                sil[dp] = 1
                if has_dark and luma is not None and luma[sp] < med_luma:
                    dark[dp] = 1
                    dark_count += 1

    return _CanonicalShape(
        silhouette=sil,
        dark=dark,
        has_dark=has_dark and dark_count > 0,
        fg_count=fg_count,
    )


def _iou(a: bytearray, b: bytearray) -> float:
    inter = 0
    union = 0
    for va, vb in zip(a, b):
        if va:
            union += 1
            if vb:
                inter += 1
        elif vb:
            union += 1
    return inter / union if union else 0.0


def elevation_fit_detailed(
    photo_mask: Union[PhotoMask, Sequence[Sequence[bool | int]], None],
    probe_renders: Sequence[ImageLike],
    *,
    elevations: Sequence[int] = PROBE_ELEVATIONS,
    grid_size: int = 128,
    target_area: float = 0.18,
    dark_weight: float = 0.5,
    white_threshold: int = 250,
) -> tuple[ElevationFit, list[ElevationScore]]:
    """Score all probe elevations and return (best ElevationFit, per-elevation scores)."""
    elev_tuple = tuple(int(e) for e in elevations)
    if len(elev_tuple) == 0:
        raise ValueError("elevations must not be empty")
    if len(probe_renders) != len(elev_tuple):
        raise ValueError(
            f"Expected {len(elev_tuple)} probe renders for elevations {elev_tuple}, "
            f"got {len(probe_renders)}"
        )

    coerced = _coerce_photo_mask(photo_mask)
    if coerced is None:
        empty_scores = [ElevationScore(e, 0.0, 0.0, 0.0) for e in elev_tuple]
        return ElevationFit(0, 0.0, 0.0), empty_scores

    pw, ph, pmask, pluma = coerced
    photo_shape = _canonicalize(
        pw,
        ph,
        pmask,
        pluma,
        grid_size=grid_size,
        target_area=target_area,
    )
    if photo_shape is None:
        empty_scores = [ElevationScore(e, 0.0, 0.0, 0.0) for e in elev_tuple]
        return ElevationFit(0, 0.0, 0.0), empty_scores

    scores: list[ElevationScore] = []
    for elev, render_src in zip(elev_tuple, probe_renders):
        r_img = load_image(render_src)
        r_mask, r_luma = _render_foreground_mask(r_img, white_threshold=white_threshold)
        r_shape = _canonicalize(
            r_img.width,
            r_img.height,
            r_mask,
            r_luma,
            grid_size=grid_size,
            target_area=target_area,
        )
        if r_shape is None:
            scores.append(ElevationScore(elev, 0.0, 0.0, 0.0))
            continue

        fit_val = _iou(photo_shape.silhouette, r_shape.silhouette)
        if photo_shape.has_dark and r_shape.has_dark:
            dark_val = _iou(photo_shape.dark, r_shape.dark)
            comb = round(fit_val + dark_weight * dark_val, 4)
        else:
            dark_val = 0.0
            comb = round(fit_val, 4)
        scores.append(
            ElevationScore(
                elevation=elev,
                fit=round(fit_val, 6),
                dark_fit=round(dark_val, 6),
                score=comb,
            )
        )

    # Pick highest combined score; ties favor lower elevation (smaller index).
    best_idx = max(range(len(scores)), key=lambda i: (scores[i].score, -i))
    baseline_idx = elev_tuple.index(0) if 0 in elev_tuple else 0
    best = scores[best_idx]
    gain = round(best.score - scores[baseline_idx].score, 6)
    return ElevationFit(elevation=best.elevation, fit=best.fit, gain=gain), scores


def elevation_fit(
    photo_mask: Union[PhotoMask, Sequence[Sequence[bool | int]], None],
    probe_renders: Sequence[ImageLike],
    *,
    elevations: Sequence[int] = PROBE_ELEVATIONS,
    grid_size: int = 128,
    target_area: float = 0.18,
    dark_weight: float = 0.5,
    white_threshold: int = 250,
) -> ElevationFit:
    """Match a photo foreground mask against 5 probe renders at (0, 10, 20, 30, 40) deg.

    Returns ``ElevationFit(elevation, fit, gain)`` (a 3-field NamedTuple).
    """
    result, _ = elevation_fit_detailed(
        photo_mask,
        probe_renders,
        elevations=elevations,
        grid_size=grid_size,
        target_area=target_area,
        dark_weight=dark_weight,
        white_threshold=white_threshold,
    )
    return result
