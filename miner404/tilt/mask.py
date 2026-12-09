"""Foreground mask extraction for reference photos.

Primary model:
    Border-ring quadratic background surface (IRLS per RGB channel) with
    soft neutral drop-shadow tolerance and edge-guarded border flood fill.
    Credit: idea of border-ring quadratic studio-background modelling for
    viewpoint matching from the R9 leader team (`forge3d-r9tilt`),
    re-implemented clean-room here.

Fallback model:
    When the border-ring surface fails (e.g., textured marble/wood countertops,
    step discontinuities, or cluttered real-scene backdrops), falls back to a
    deterministic multi-modal border-palette + center-seeded iterative
    two-class color-mixture segmenter with spatial smoothing.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from typing import Sequence

from ._image import ImageLike, RGBImage, load_image, resize_box


@dataclass(frozen=True)
class PhotoMask:
    """Foreground segmentation result for a reference photo."""

    width: int
    height: int
    mask: bytes  # row-major 0/1 bytes of length width * height
    luma: bytes  # row-major 0..255 Rec.601 luminance bytes of length width * height
    method: str  # "border_quadratic" | "textured_fallback" | "failed"
    valid: bool
    foreground_fraction: float
    rim_foreground_fraction: float

    def as_2d(self) -> list[list[bool]]:
        """Return the foreground mask as a height x width list of booleans."""
        w, h, m = self.width, self.height, self.mask
        return [[bool(m[y * w + x]) for x in range(w)] for y in range(h)]

    def bounding_box(self) -> tuple[int, int, int, int] | None:
        """Return (x_min, y_min, x_max, y_max) inclusive of foreground pixels, or None."""
        w, h, m = self.width, self.height, self.mask
        x0, y0, x1, y1 = w, h, -1, -1
        for y in range(h):
            row_off = y * w
            for x in range(w):
                if m[row_off + x]:
                    if x < x0:
                        x0 = x
                    if x > x1:
                        x1 = x
                    if y < y0:
                        y0 = y
                    if y > y1:
                        y1 = y
        if x1 < x0:
            return None
        return (x0, y0, x1, y1)


def _solve_linear_6x6(a: list[list[float]], b: list[float]) -> list[float]:
    """Solve a 6x6 linear system with partial pivoting and tiny Tikhonov ridge."""
    n = 6
    mat = [row[:] + [b[i]] for i, row in enumerate(a)]
    for i in range(n):
        mat[i][i] += 1e-6

    for col in range(n):
        piv = col
        best = abs(mat[col][col])
        for row in range(col + 1, n):
            val = abs(mat[row][col])
            if val > best:
                best = val
                piv = row
        if piv != col:
            mat[col], mat[piv] = mat[piv], mat[col]
        diag = mat[col][col]
        if abs(diag) < 1e-12:
            continue
        inv_diag = 1.0 / diag
        prow = mat[col]
        for j in range(col, n + 1):
            prow[j] *= inv_diag
        for row in range(n):
            if row == col:
                continue
            factor = mat[row][col]
            if factor == 0.0:
                continue
            rrow = mat[row]
            for j in range(col, n + 1):
                rrow[j] -= factor * prow[j]

    return [mat[i][n] for i in range(n)]


def _percentile(sorted_vals: Sequence[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = max(0.0, min(1.0, q)) * (len(sorted_vals) - 1)
    lo = int(pos)
    hi = min(len(sorted_vals) - 1, lo + 1)
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def _rgb_gradient(img: RGBImage) -> list[float]:
    """Per-pixel central-difference max-channel gradient magnitude."""
    w, h, raw = img.width, img.height, img.data
    grad = [0.0] * (w * h)
    stride = w * 3
    for y in range(h):
        ym = y - 1 if y > 0 else 0
        yp = y + 1 if y + 1 < h else h - 1
        row_m = ym * stride
        row_0 = y * stride
        row_p = yp * stride
        out_row = y * w
        for x in range(w):
            xm = x - 1 if x > 0 else 0
            xp = x + 1 if x + 1 < w else w - 1
            i_l = row_0 + xm * 3
            i_r = row_0 + xp * 3
            i_u = row_m + x * 3
            i_d = row_p + x * 3
            gx_r = abs(raw[i_r] - raw[i_l])
            gx_g = abs(raw[i_r + 1] - raw[i_l + 1])
            gx_b = abs(raw[i_r + 2] - raw[i_l + 2])
            gy_r = abs(raw[i_d] - raw[i_u])
            gy_g = abs(raw[i_d + 1] - raw[i_u + 1])
            gy_b = abs(raw[i_d + 2] - raw[i_u + 2])
            g_r = gx_r + gy_r
            g_g = gx_g + gy_g
            g_b = gx_b + gy_b
            m = g_r if g_r >= g_g else g_g
            if g_b > m:
                m = g_b
            grad[out_row + x] = 0.5 * m
    return grad


def _morph_erode(mask: bytearray, w: int, h: int) -> bytearray:
    out = bytearray(w * h)
    for y in range(h):
        y0 = y - 1 if y > 0 else 0
        y1 = y + 1 if y + 1 < h else h - 1
        out_row = y * w
        for x in range(w):
            if not mask[out_row + x]:
                continue
            x0 = x - 1 if x > 0 else 0
            x1 = x + 1 if x + 1 < w else w - 1
            keep = 1
            for ny in range(y0, y1 + 1):
                nrow = ny * w
                for nx in range(x0, x1 + 1):
                    if not mask[nrow + nx]:
                        keep = 0
                        break
                if not keep:
                    break
            out[out_row + x] = keep
    return out


def _morph_dilate(mask: bytearray, w: int, h: int) -> bytearray:
    out = bytearray(w * h)
    for y in range(h):
        y0 = y - 1 if y > 0 else 0
        y1 = y + 1 if y + 1 < h else h - 1
        out_row = y * w
        for x in range(w):
            if mask[out_row + x]:
                out[out_row + x] = 1
                continue
            x0 = x - 1 if x > 0 else 0
            x1 = x + 1 if x + 1 < w else w - 1
            hit = 0
            for ny in range(y0, y1 + 1):
                nrow = ny * w
                for nx in range(x0, x1 + 1):
                    if mask[nrow + nx]:
                        hit = 1
                        break
                if hit:
                    break
            out[out_row + x] = hit
    return out


def _open_close(mask: bytearray, w: int, h: int) -> bytearray:
    opened = _morph_dilate(_morph_erode(mask, w, h), w, h)
    return _morph_erode(_morph_dilate(opened, w, h), w, h)


def _connected_components(mask: bytearray, w: int, h: int) -> list[list[int]]:
    visited = bytearray(w * h)
    comps: list[list[int]] = []
    q: deque[int] = deque()
    for start in range(w * h):
        if not mask[start] or visited[start]:
            continue
        visited[start] = 1
        q.append(start)
        comp: list[int] = []
        while q:
            p = q.popleft()
            comp.append(p)
            x = p % w
            y = p // w
            if x > 0:
                np = p - 1
                if mask[np] and not visited[np]:
                    visited[np] = 1
                    q.append(np)
            if x + 1 < w:
                np = p + 1
                if mask[np] and not visited[np]:
                    visited[np] = 1
                    q.append(np)
            if y > 0:
                np = p - w
                if mask[np] and not visited[np]:
                    visited[np] = 1
                    q.append(np)
            if y + 1 < h:
                np = p + w
                if mask[np] and not visited[np]:
                    visited[np] = 1
                    q.append(np)
        comps.append(comp)
    return comps


def _fill_interior_holes(mask: bytearray, w: int, h: int) -> bytearray:
    """Fill 0-valued holes that are not connected to the image perimeter."""
    bg = bytearray(w * h)
    q: deque[int] = deque()
    for x in range(w):
        for p in (x, (h - 1) * w + x):
            if not mask[p] and not bg[p]:
                bg[p] = 1
                q.append(p)
    for y in range(1, h - 1):
        for p in (y * w, y * w + (w - 1)):
            if not mask[p] and not bg[p]:
                bg[p] = 1
                q.append(p)
    while q:
        p = q.popleft()
        x = p % w
        y = p // w
        if x > 0 and not mask[p - 1] and not bg[p - 1]:
            bg[p - 1] = 1
            q.append(p - 1)
        if x + 1 < w and not mask[p + 1] and not bg[p + 1]:
            bg[p + 1] = 1
            q.append(p + 1)
        if y > 0 and not mask[p - w] and not bg[p - w]:
            bg[p - w] = 1
            q.append(p - w)
        if y + 1 < h and not mask[p + w] and not bg[p + w]:
            bg[p + w] = 1
            q.append(p + w)
    out = bytearray(w * h)
    for p in range(w * h):
        out[p] = 0 if bg[p] else 1
    return out


def _rim_foreground_fraction(mask: bytearray | bytes, w: int, h: int, rim_band: int) -> float:
    total = 0
    fg = 0
    for y in range(h):
        row_off = y * w
        if y < rim_band or y >= h - rim_band:
            total += w
            for x in range(w):
                if mask[row_off + x]:
                    fg += 1
        else:
            for x in range(rim_band):
                total += 1
                if mask[row_off + x]:
                    fg += 1
            for x in range(w - rim_band, w):
                total += 1
                if mask[row_off + x]:
                    fg += 1
    return fg / total if total else 0.0


def _fit_quadratic_border(
    img: RGBImage,
    band: int,
    iterations: int = 4,
) -> tuple[list[float], list[float], list[float], list[float]]:
    """Iteratively reweighted 6-term quadratic surface fit to the border ring."""
    w, h, raw = img.width, img.height, img.data
    inv_w = 2.0 / max(1, w - 1)
    inv_h = 2.0 / max(1, h - 1)

    samples: list[tuple[tuple[float, float, float, float, float, float], float, float, float]] = []
    for y in range(h):
        v = y * inv_h - 1.0
        vv = v * v
        on_tb = y < band or y >= h - band
        row_base = y * w * 3
        for x in range(w):
            if not on_tb and band <= x < w - band:
                continue
            u = x * inv_w - 1.0
            base = row_base + x * 3
            samples.append(((1.0, u, v, u * u, vv, u * v), float(raw[base]), float(raw[base + 1]), float(raw[base + 2])))

    n_s = len(samples)
    weights = [1.0] * n_s
    cr = [0.0] * 6
    cg = [0.0] * 6
    cb = [0.0] * 6
    residuals = [0.0] * n_s

    for it in range(iterations):
        ata = [[0.0] * 6 for _ in range(6)]
        br = [0.0] * 6
        bg = [0.0] * 6
        bb = [0.0] * 6

        for idx in range(n_s):
            wt = weights[idx]
            phi, r, g, b = samples[idx]
            for i in range(6):
                wpi = wt * phi[i]
                br[i] += wpi * r
                bg[i] += wpi * g
                bb[i] += wpi * b
                row_a = ata[i]
                for j in range(i, 6):
                    row_a[j] += wpi * phi[j]
        for i in range(6):
            for j in range(i):
                ata[i][j] = ata[j][i]

        cr = _solve_linear_6x6(ata, br)
        cg = _solve_linear_6x6(ata, bg)
        cb = _solve_linear_6x6(ata, bb)

        for idx in range(n_s):
            phi, r, g, b = samples[idx]
            pr = (
                cr[0] + cr[1] * phi[1] + cr[2] * phi[2]
                + cr[3] * phi[3] + cr[4] * phi[4] + cr[5] * phi[5]
            )
            pg = (
                cg[0] + cg[1] * phi[1] + cg[2] * phi[2]
                + cg[3] * phi[3] + cg[4] * phi[4] + cg[5] * phi[5]
            )
            pb = (
                cb[0] + cb[1] * phi[1] + cb[2] * phi[2]
                + cb[3] * phi[3] + cb[4] * phi[4] + cb[5] * phi[5]
            )
            dr = r - pr
            dg = g - pg
            db = b - pb
            residuals[idx] = math.sqrt(dr * dr + dg * dg + db * db)

        if it + 1 < iterations:
            s_res = sorted(residuals)
            mad = _percentile(s_res, 0.5)
            huber = max(5.0, 2.5 * mad)
            trim = max(14.0, 4.5 * mad)
            for idx in range(n_s):
                err = residuals[idx]
                if err <= huber:
                    weights[idx] = 1.0
                elif err <= trim:
                    weights[idx] = huber / err
                else:
                    weights[idx] = 0.02

    return cr, cg, cb, residuals


def _border_quadratic_mask(
    img: RGBImage,
    luma: bytes,
    grad: list[float],
    band: int,
    rim_band: int,
) -> PhotoMask | None:
    """Primary border-ring quadratic background segmenter."""
    w, h, raw = img.width, img.height, img.data
    n_px = w * h
    cr, cg, cb, border_res = _fit_quadratic_border(img, band=band, iterations=4)

    s_res = sorted(border_res)
    mad_res = _percentile(s_res, 0.5)
    p85_res = _percentile(s_res, 0.85)
    p92_res = _percentile(s_res, 0.92)

    # Reject non-uniform / multi-modal / textured backdrops early.
    if mad_res > 20.0 or p85_res > 38.0 or p92_res > 55.0:
        return None

    border_grads: list[float] = []
    for y in range(h):
        on_tb = y < band or y >= h - band
        row_off = y * w
        for x in range(w):
            if on_tb or x < band or x >= w - band:
                border_grads.append(grad[row_off + x])
    border_grads.sort()
    g_p75 = _percentile(border_grads, 0.75)

    color_tol = max(13.0, 3.2 * mad_res + 6.5)
    edge_tol = max(10.0, 2.5 * g_p75 + 4.5)
    strong_edge = 2.5 * edge_tol

    inv_w = 2.0 / max(1, w - 1)
    inv_h = 2.0 / max(1, h - 1)
    u_coords = [x * inv_w - 1.0 for x in range(w)]
    uu_coords = [u * u for u in u_coords]

    # Classify each pixel as passable background (near plane or soft neutral shadow).
    passable = bytearray(n_px)
    seed_ok = bytearray(n_px)
    seed_tol = 1.45 * color_tol

    for y in range(h):
        v = y * inv_h - 1.0
        vv = v * v
        row_off = y * w
        raw_row = row_off * 3
        cr0 = cr[0] + cr[2] * v + cr[4] * vv
        cg0 = cg[0] + cg[2] * v + cg[4] * vv
        cb0 = cb[0] + cb[2] * v + cb[4] * vv
        cr1 = cr[1] + cr[5] * v
        cg1 = cg[1] + cg[5] * v
        cb1 = cb[1] + cb[5] * v
        cr3, cg3, cb3 = cr[3], cg[3], cb[3]
        for x in range(w):
            p = row_off + x
            u = u_coords[x]
            uu = uu_coords[x]
            pr = cr0 + cr1 * u + cr3 * uu
            pg = cg0 + cg1 * u + cg3 * uu
            pb = cb0 + cb1 * u + cb3 * uu
            base = raw_row + x * 3
            r = raw[base]
            g = raw[base + 1]
            b = raw[base + 2]
            dr = r - pr
            dg = g - pg
            db = b - pb
            err = math.sqrt(dr * dr + dg * dg + db * db)
            gp = grad[p]

            if err <= seed_tol and gp < strong_edge:
                seed_ok[p] = 1
            if gp >= strong_edge:
                continue
            if err <= color_tol:
                passable[p] = 1
                continue
            # Soft neutral drop-shadow check
            if gp < edge_tol:
                bg_lum = 0.299 * pr + 0.587 * pg + 0.114 * pb
                px_lum = float(luma[p])
                if bg_lum > 15.0 and 0.35 * bg_lum < px_lum < bg_lum:
                    ratio = px_lum / bg_lum
                    t_r = abs(r - ratio * pr)
                    t_g = abs(g - ratio * pg)
                    t_b = abs(b - ratio * pb)
                    tint = t_r if t_r >= t_g else t_g
                    if t_b > tint:
                        tint = t_b
                    if tint <= 9.0:
                        passable[p] = 1

    # Border-seeded BFS flood fill of background
    visited = bytearray(n_px)
    q: deque[int] = deque()
    for x in range(w):
        for p in (x, (h - 1) * w + x):
            if (passable[p] or seed_ok[p]) and not visited[p]:
                visited[p] = 1
                q.append(p)
    for y in range(1, h - 1):
        for p in (y * w, y * w + (w - 1)):
            if (passable[p] or seed_ok[p]) and not visited[p]:
                visited[p] = 1
                q.append(p)

    while q:
        p = q.popleft()
        x = p % w
        y = p // w
        if x > 0:
            np = p - 1
            if passable[np] and not visited[np]:
                visited[np] = 1
                q.append(np)
        if x + 1 < w:
            np = p + 1
            if passable[np] and not visited[np]:
                visited[np] = 1
                q.append(np)
        if y > 0:
            np = p - w
            if passable[np] and not visited[np]:
                visited[np] = 1
                q.append(np)
        if y + 1 < h:
            np = p + w
            if passable[np] and not visited[np]:
                visited[np] = 1
                q.append(np)

    fg = bytearray(n_px)
    for p in range(n_px):
        fg[p] = 0 if visited[p] else 1

    fg = _open_close(fg, w, h)
    comps = _connected_components(fg, w, h)
    if not comps:
        return None
    max_comp = max(len(c) for c in comps)
    min_keep = max(1, max_comp // 25)
    cleaned = bytearray(n_px)
    fg_count = 0
    for c in comps:
        if len(c) >= min_keep:
            fg_count += len(c)
            for p in c:
                cleaned[p] = 1

    min_fg = max(40, round(0.0015 * n_px))
    max_fg = round(0.88 * n_px)
    rim_frac = _rim_foreground_fraction(cleaned, w, h, rim_band)
    fg_frac = fg_count / n_px

    if fg_count < min_fg or fg_count > max_fg or rim_frac > 0.15:
        return None

    return PhotoMask(
        width=w,
        height=h,
        mask=bytes(cleaned),
        luma=luma,
        method="border_quadratic",
        valid=True,
        foreground_fraction=round(fg_frac, 6),
        rim_foreground_fraction=round(rim_frac, 6),
    )


def _kmeans_deterministic(
    points: list[tuple[float, float, float]],
    k: int,
    iterations: int = 6,
    var_floor: float = 120.0,
) -> list[tuple[tuple[float, float, float], tuple[float, float, float]]]:
    """Deterministic farthest-point k-means returning (mean_rgb, var_rgb) clusters."""
    if not points:
        return []
    n = len(points)
    k = min(k, n)

    # First center: point closest to global mean (100% deterministic)
    mr = sum(p[0] for p in points) / n
    mg = sum(p[1] for p in points) / n
    mb = sum(p[2] for p in points) / n
    best_idx = 0
    best_d = float("inf")
    for i, (r, g, b) in enumerate(points):
        d = (r - mr) ** 2 + (g - mg) ** 2 + (b - mb) ** 2
        if d < best_d:
            best_d = d
            best_idx = i
    centers = [points[best_idx]]

    # Farthest-point seeding for remaining centers
    min_d2 = [
        (p[0] - centers[0][0]) ** 2 + (p[1] - centers[0][1]) ** 2 + (p[2] - centers[0][2]) ** 2
        for p in points
    ]
    for _ in range(1, k):
        far_idx = 0
        far_val = -1.0
        for i, d2 in enumerate(min_d2):
            if d2 > far_val:
                far_val = d2
                far_idx = i
        if far_val <= 1.0:
            break
        c = points[far_idx]
        centers.append(c)
        cr, cg, cb = c
        for i, (r, g, b) in enumerate(points):
            d2 = (r - cr) ** 2 + (g - cg) ** 2 + (b - cb) ** 2
            if d2 < min_d2[i]:
                min_d2[i] = d2

    k_actual = len(centers)
    assign = [0] * n

    for _ in range(iterations):
        sums_r = [0.0] * k_actual
        sums_g = [0.0] * k_actual
        sums_b = [0.0] * k_actual
        counts = [0] * k_actual
        for i, (r, g, b) in enumerate(points):
            best_c = 0
            best_dist = float("inf")
            for ci in range(k_actual):
                cr, cg, cb = centers[ci]
                d = (r - cr) ** 2 + (g - cg) ** 2 + (b - cb) ** 2
                if d < best_dist:
                    best_dist = d
                    best_c = ci
            assign[i] = best_c
            sums_r[best_c] += r
            sums_g[best_c] += g
            sums_b[best_c] += b
            counts[best_c] += 1
        for ci in range(k_actual):
            if counts[ci] > 0:
                inv = 1.0 / counts[ci]
                centers[ci] = (sums_r[ci] * inv, sums_g[ci] * inv, sums_b[ci] * inv)

    var_r = [0.0] * k_actual
    var_g = [0.0] * k_actual
    var_b = [0.0] * k_actual
    counts = [0] * k_actual
    for i, (r, g, b) in enumerate(points):
        ci = assign[i]
        cr, cg, cb = centers[ci]
        var_r[ci] += (r - cr) ** 2
        var_g[ci] += (g - cg) ** 2
        var_b[ci] += (b - cb) ** 2
        counts[ci] += 1

    clusters: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
    for ci in range(k_actual):
        if counts[ci] == 0:
            continue
        inv = 1.0 / counts[ci]
        vr = max(var_floor, var_r[ci] * inv)
        vg = max(var_floor, var_g[ci] * inv)
        vb = max(var_floor, var_b[ci] * inv)
        clusters.append((centers[ci], (vr, vg, vb)))
    return clusters


def _box_smooth_3x3(vals: list[float], w: int, h: int) -> list[float]:
    out = [0.0] * (w * h)
    for y in range(h):
        y0 = y - 1 if y > 0 else 0
        y1 = y + 1 if y + 1 < h else h - 1
        out_row = y * w
        for x in range(w):
            x0 = x - 1 if x > 0 else 0
            x1 = x + 1 if x + 1 < w else w - 1
            s = 0.0
            cnt = 0
            for ny in range(y0, y1 + 1):
                nrow = ny * w
                for nx in range(x0, x1 + 1):
                    s += vals[nrow + nx]
                    cnt += 1
            out[out_row + x] = s / cnt
    return out


def _cluster_min_nll(
    r: float,
    g: float,
    b: float,
    clusters: list[tuple[tuple[float, float, float], tuple[float, float, float]]],
) -> float:
    """Minimum negative log-likelihood proxy across diagonal-Gaussian RGB clusters."""
    best = float("inf")
    for (mr, mg, mb), (vr, vg, vb) in clusters:
        dr = r - mr
        dg = g - mg
        db = b - mb
        # Emphasize opponent chroma difference alongside RGB distance so
        # colored foreground objects cleanly separate from gray textured stone.
        d_rg = (r - g) - (mr - mg)
        d_gb = (g - b) - (mg - mb)
        v_ch = max(40.0, 0.25 * (vr + vg + vb))
        score = (
            (dr * dr) / vr
            + (dg * dg) / vg
            + (db * db) / vb
            + 0.75 * ((d_rg * d_rg + d_gb * d_gb) / v_ch)
            + 0.5 * math.log(vr * vg * vb)
        )
        if score < best:
            best = score
    return best


def _textured_fallback_mask(
    img: RGBImage,
    luma: bytes,
    rim_band: int,
) -> PhotoMask | None:
    """Fallback foreground segmenter for textured / non-uniform real-scene backgrounds."""
    w, h, raw = img.width, img.height, img.data
    n_px = w * h
    frame = max(6, round(0.065 * min(w, h)))

    # Collect border background samples (subsampled by 2 for speed on large images)
    bg_samples: list[tuple[float, float, float]] = []
    step = 2 if min(w, h) >= 160 else 1
    for y in range(0, h, step):
        on_tb = y < frame or y >= h - frame
        row_base = y * w * 3
        for x in range(0, w, step):
            if on_tb or x < frame or x >= w - frame:
                base = row_base + x * 3
                bg_samples.append((float(raw[base]), float(raw[base + 1]), float(raw[base + 2])))

    bg_clusters = _kmeans_deterministic(bg_samples, k=5, iterations=6, var_floor=140.0)
    if not bg_clusters:
        return None

    # Compute initial background dissimilarity map
    d_bg = [0.0] * n_px
    border_scores: list[float] = []
    idx = 0
    for y in range(h):
        on_tb = y < frame or y >= h - frame
        row_off = y * w
        for x in range(w):
            r = float(raw[idx])
            g = float(raw[idx + 1])
            b = float(raw[idx + 2])
            idx += 3
            val = _cluster_min_nll(r, g, b, bg_clusters)
            d_bg[row_off + x] = val
            if on_tb or x < frame or x >= w - frame:
                border_scores.append(val)

    border_scores.sort()
    bg_p50 = _percentile(border_scores, 0.50)
    bg_p90 = _percentile(border_scores, 0.90)
    bg_spread = max(1.0, bg_p90 - bg_p50)

    # Seed initial foreground inside central ellipse where color clearly departs from border
    cx = 0.5 * (w - 1)
    cy = 0.5 * (h - 1)
    rx = max(1.0, 0.36 * w)
    ry = max(1.0, 0.36 * h)

    seed_thresh = bg_p90 + 0.8 * bg_spread
    fg_seeds: list[tuple[float, float, float]] = []
    center_candidates: list[tuple[float, int]] = []
    for y in range(h):
        dy = (y - cy) / ry
        dy2 = dy * dy
        if dy2 > 1.0:
            continue
        row_off = y * w
        for x in range(w):
            dx = (x - cx) / rx
            if dx * dx + dy2 <= 1.0:
                p = row_off + x
                sc = d_bg[p]
                center_candidates.append((sc, p))
                if sc >= seed_thresh:
                    base = p * 3
                    fg_seeds.append((float(raw[base]), float(raw[base + 1]), float(raw[base + 2])))

    if not center_candidates:
        return None

    # If the scene is completely flat/uniform, abort cleanly.
    center_candidates.sort(key=lambda t: t[0], reverse=True)
    top_center_score = center_candidates[min(len(center_candidates) - 1, max(10, len(center_candidates) // 25))][0]
    if top_center_score < bg_p90 + 0.35:
        return None

    if len(fg_seeds) < max(25, len(center_candidates) // 20):
        take = max(25, len(center_candidates) // 5)
        fg_seeds = []
        for _, p in center_candidates[:take]:
            base = p * 3
            fg_seeds.append((float(raw[base]), float(raw[base + 1]), float(raw[base + 2])))

    # Subsample seeds deterministically if very large
    if len(fg_seeds) > 2000:
        stride_s = max(1, len(fg_seeds) // 2000)
        fg_seeds = fg_seeds[::stride_s]

    fg_clusters = _kmeans_deterministic(fg_seeds, k=3, iterations=6, var_floor=160.0)
    if not fg_clusters:
        return None

    # Precompute gentle border prior (penalizes outer rim from being foreground)
    prior = [0.0] * n_px
    for y in range(h):
        dy_edge = min(y, h - 1 - y)
        row_off = y * w
        for x in range(w):
            d_edge = min(dy_edge, x, w - 1 - x)
            if d_edge < frame:
                prior[row_off + x] = -2.4 * (1.0 - d_edge / frame)

    # Iterative two-class color-mixture refinement with spatial smoothing
    prob = [0.0] * n_px
    cur_mask = bytearray(n_px)
    for it in range(3):
        idx = 0
        for p in range(n_px):
            r = float(raw[idx])
            g = float(raw[idx + 1])
            b = float(raw[idx + 2])
            idx += 3
            nll_bg = _cluster_min_nll(r, g, b, bg_clusters)
            nll_fg = _cluster_min_nll(r, g, b, fg_clusters)
            llr = 0.5 * (nll_bg - nll_fg) + prior[p]
            # Clamp to avoid math.exp overflow
            if llr > 12.0:
                prob[p] = 1.0
            elif llr < -12.0:
                prob[p] = 0.0
            else:
                prob[p] = 1.0 / (1.0 + math.exp(-llr))

        prob = _box_smooth_3x3(prob, w, h)
        prob = _box_smooth_3x3(prob, w, h)

        new_fg: list[tuple[float, float, float]] = []
        new_bg: list[tuple[float, float, float]] = list(bg_samples)
        for p in range(n_px):
            if prob[p] >= 0.58:
                cur_mask[p] = 1
                if p % 2 == 0:
                    base = p * 3
                    new_fg.append((float(raw[base]), float(raw[base + 1]), float(raw[base + 2])))
            else:
                cur_mask[p] = 0
                if p % 8 == 0:
                    base = p * 3
                    new_bg.append((float(raw[base]), float(raw[base + 1]), float(raw[base + 2])))

        if len(new_fg) < 20:
            return None
        if it + 1 < 3:
            if len(new_fg) > 2000:
                new_fg = new_fg[:: max(1, len(new_fg) // 2000)]
            if len(new_bg) > 3000:
                new_bg = new_bg[:: max(1, len(new_bg) // 3000)]
            fg_clusters = _kmeans_deterministic(new_fg, k=3, iterations=5, var_floor=160.0)
            bg_clusters = _kmeans_deterministic(new_bg, k=5, iterations=5, var_floor=140.0)

    # Post-process: keep central components, fill interior holes, open/close
    cur_mask = _open_close(cur_mask, w, h)
    comps = _connected_components(cur_mask, w, h)
    if not comps:
        return None

    # Score each component by overlap with central 70% box and reject rim-hugging slabs
    x_lo, x_hi = int(0.15 * w), int(0.85 * w)
    y_lo, y_hi = int(0.15 * h), int(0.85 * h)
    kept_comps: list[list[int]] = []
    for c in comps:
        in_center = 0
        on_rim = 0
        for p in c:
            x = p % w
            y = p // w
            if x_lo <= x <= x_hi and y_lo <= y <= y_hi:
                in_center += 1
            if x < rim_band or x >= w - rim_band or y < rim_band or y >= h - rim_band:
                on_rim += 1
        if in_center > 0 and on_rim / len(c) < 0.25:
            kept_comps.append(c)

    if not kept_comps:
        return None

    max_len = max(len(c) for c in kept_comps)
    min_keep = max(1, max_len // 20)
    cleaned = bytearray(n_px)
    for c in kept_comps:
        if len(c) >= min_keep:
            for p in c:
                cleaned[p] = 1

    cleaned = _fill_interior_holes(cleaned, w, h)
    fg_count = sum(cleaned)
    fg_frac = fg_count / n_px
    rim_frac = _rim_foreground_fraction(cleaned, w, h, rim_band)

    if fg_frac < 0.006 or fg_frac > 0.85 or rim_frac > 0.20:
        return None

    return PhotoMask(
        width=w,
        height=h,
        mask=bytes(cleaned),
        luma=luma,
        method="textured_fallback",
        valid=True,
        foreground_fraction=round(fg_frac, 6),
        rim_foreground_fraction=round(rim_frac, 6),
    )


def photo_mask(
    photo: ImageLike,
    *,
    work_size: int = 256,
    allow_fallback: bool = True,
) -> PhotoMask:
    """Extract a foreground mask from a reference photo.

    Tries the border-ring quadratic background model first. When that fails on
    textured or non-uniform backgrounds (and ``allow_fallback`` is True), runs
    the deterministic multi-modal border-palette + center-seeded fallback.
    """
    img = resize_box(load_image(photo), work_size)
    w, h = img.width, img.height
    luma = img.luma_bytes()
    band = max(4, round(max(w, h) * 12 / 512))
    rim_band = max(2, band // 2)

    grad = _rgb_gradient(img)
    primary = _border_quadratic_mask(img, luma, grad, band=band, rim_band=rim_band)
    if primary is not None:
        return primary

    if allow_fallback:
        fallback = _textured_fallback_mask(img, luma, rim_band=rim_band)
        if fallback is not None:
            return fallback

    return PhotoMask(
        width=w,
        height=h,
        mask=bytes(w * h),
        luma=luma,
        method="failed",
        valid=False,
        foreground_fraction=0.0,
        rim_foreground_fraction=0.0,
    )
