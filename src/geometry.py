"""Resolution and aspect-ratio geometry, strip decoding, and visual overlays."""

from __future__ import annotations

import math
import random
from functools import lru_cache
from typing import Any

import numpy as np
from PIL import Image, ImageDraw, ImageFont

SCALE = 1000.0
_SPAN_PCT = {"col": "x {a}-{b}% from the left", "row": "y {a}-{b}% from the top"}


def _pct(value: float) -> str:
    return f"{value / 10:.1f}".removesuffix(".0")


@lru_cache(maxsize=32)
def strip_options(axis: str, n_strips: int = 64) -> tuple[dict[str, str], dict[str, int]]:
    """Deterministic shuffled strip options (`v1..vN` or `h1..hN`) for one screen axis."""
    assert axis in _SPAN_PCT, axis
    assert 2 <= n_strips <= 255
    rng = random.Random(f"{axis}{n_strips}")
    numbers = list(range(1, n_strips + 1))
    rng.shuffle(numbers)
    order = list(range(n_strips))
    rng.shuffle(order)
    prefix = "v" if axis == "col" else "h"
    described: dict[str, str] = {}
    to_index: dict[str, int] = {}
    for idx in order:
        oid = f"{prefix}{numbers[idx]}"
        lo = idx * SCALE / n_strips
        hi = (idx + 1) * SCALE / n_strips
        described[oid] = _SPAN_PCT[axis].format(a=_pct(lo), b=_pct(hi))
        to_index[oid] = idx
    return described, to_index


def decode_strip_vec(answer: dict[str, Any], axis: str, n_strips: int = 64) -> list[float]:
    """Decode a decision answer into a normalized 1D probability vector of length `n_strips`."""
    _, to_index = strip_options(axis, n_strips)
    vec = [0.0] * n_strips
    probs = answer.get("probabilities") or {}
    if probs:
        for oid, p in probs.items():
            if oid in to_index:
                vec[to_index[oid]] = float(p)
    else:
        choice = answer.get("choice")
        if choice in to_index:
            vec[to_index[choice]] = 1.0
    total = sum(vec)
    if total > 0:
        vec = [v / total for v in vec]
    return vec


def axis_center_top3(vec: list[float]) -> float:
    """Probability-weighted center in `[0, 1000]` around the peak strip and its two neighbors."""
    n = len(vec)
    if n == 0 or sum(vec) <= 0:
        return SCALE * 0.5
    best = max(range(n), key=lambda i: vec[i])
    lo, hi = max(0, best - 1), min(n - 1, best + 1)
    mass = sum(vec[i] for i in range(lo, hi + 1))
    if mass <= 0:
        return (best + 0.5) * SCALE / n
    center = sum((i + 0.5) * vec[i] for i in range(lo, hi + 1)) / mass
    return center * SCALE / n


def choose_s1_layout(w: int, h: int) -> tuple[bool, int, int]:
    """Choose Stage-1 layout `(use_tiled, cols, rows)` purely from image dimensions."""
    if max(w, h) < 2800:
        return (False, 1, 1)
    ar = w / float(max(1, h))
    if ar >= 2.5:
        return (True, 4, 1)
    if ar <= 0.40:
        return (True, 1, 4)
    if ar < 0.75:
        return (True, 1, 2)
    return (True, 2, 2)


def part_bounds(
    r: int, c: int, rows: int, cols: int, w: int, h: int, overlap_frac: float = 0.06
) -> tuple[int, int, int, int]:
    cw, ch = w / float(cols), h / float(rows)
    px, py = cw * overlap_frac, ch * overlap_frac
    x0 = max(0, math.floor(c * cw - px))
    y0 = max(0, math.floor(r * ch - py))
    x1 = min(w, math.ceil((c + 1) * cw + px))
    y1 = min(h, math.ceil((r + 1) * ch + py))
    return (x0, y0, x1, y1)


def part_desc(r: int, c: int, rows: int, cols: int) -> str:
    if cols == 1:
        v_lbl = (
            ["top", "bottom"][r]
            if rows == 2
            else (["top", "upper-middle", "lower-middle", "bottom"][r] if rows == 4 else f"row-{r}")
        )
        return f"{v_lbl}-half" if rows == 2 else v_lbl
    h_lbl = (
        ["left", "right"][c]
        if cols == 2
        else (
            ["left", "center", "right"][c]
            if cols == 3
            else (["far-left", "center-left", "center-right", "far-right"][c] if cols == 4 else f"col-{c}")
        )
    )
    if rows == 1:
        return f"{h_lbl}-half" if cols == 2 else h_lbl
    v_lbl = (
        ["top", "bottom"][r]
        if rows == 2
        else (
            ["top", "middle", "bottom"][r]
            if rows == 3
            else (["top", "upper-middle", "lower-middle", "bottom"][r] if rows == 4 else f"row-{r}")
        )
    )
    return f"{v_lbl}-{h_lbl}"


def compute_dynamic_crop_box(
    cx: float,
    cy: float,
    w: int,
    h: int,
    *,
    confident: bool,
    zoom_frac: float = 0.22,
    crop_scale: float = 1.0,
) -> tuple[int, int, int, int]:
    """Compute Stage-2 crop box purely from `(w, h)` resolution and aspect ratio."""
    ar = w / float(max(1, h))
    if ar >= 2.5:
        cw = (0.15 if confident else 0.18) * w
        ch = min(0.28 * h, max(0.22 * h, 320.0))
    elif ar >= 0.90 and w >= 1920:
        if confident:
            cw = (0.17 if w >= 3400 else 0.19) * w
            ch = 0.22 * h
        else:
            cw = zoom_frac * w
            ch = zoom_frac * h
    elif ar < 0.90:
        cw = min(float(w), max((0.80 if confident else 0.92) * w, 720.0))
        ch = min(float(h), max((0.34 if confident else 0.42) * h, 0.78 * cw))
    else:
        cw = max((0.19 if confident else 0.22) * w, min(float(w), max(460.0, 0.42 * w)))
        ch = max(0.22 * h, min(float(h), max(320.0, 0.42 * h)))

    if crop_scale != 1.0:
        cw *= crop_scale
        ch *= crop_scale

    cw = min(float(w), max(120.0, cw))
    ch = min(float(h), max(120.0, ch))
    x0 = int(max(0, min(w - round(cw), round(cx - cw * 0.5))))
    y0 = int(max(0, min(h - round(ch), round(cy - ch * 0.5))))
    x1 = int(min(w, x0 + round(cw)))
    y1 = int(min(h, y0 + round(ch)))
    return (x0, y0, x1, y1)


def extract_2d_peaks(
    col_vec: list[float],
    row_vec: list[float],
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    *,
    max_peaks: int = 4,
    screen_w: int,
    screen_h: int,
) -> list[dict[str, Any]]:
    """Extract top spatially separated local 2D modes from the outer product `row x col`."""
    c_arr = np.asarray(col_vec, dtype=np.float64)
    r_arr = np.asarray(row_vec, dtype=np.float64)
    nc, nr = len(c_arr), len(r_arr)
    if nc == 0 or nr == 0:
        return []
    surf = np.outer(r_arr, c_arr)
    pad = np.pad(surf, 1, mode="edge")
    smooth = (
        pad[:-2, :-2] + pad[:-2, 1:-1] + pad[:-2, 2:]
        + pad[1:-1, :-2] + pad[1:-1, 1:-1] + pad[1:-1, 2:]
        + pad[2:, :-2] + pad[2:, 1:-1] + pad[2:, 2:]
    )
    min_sep_x = 0.12 * screen_w
    min_sep_y = 0.14 * screen_h
    order = np.argsort(smooth.ravel())[::-1]
    peaks: list[dict[str, Any]] = []
    cw, ch = x1 - x0, y1 - y0
    for flat in order[:400]:
        pr, pc = divmod(int(flat), nc)
        r0, r1 = max(0, pr - 1), min(nr, pr + 2)
        c0, c1 = max(0, pc - 1), min(nc, pc + 2)
        patch = surf[r0:r1, c0:c1]
        pm = float(patch.sum())
        if pm <= 0:
            continue
        rr_g, cc_g = np.mgrid[r0:r1, c0:c1]
        u = (float(np.sum(cc_g * patch)) / pm + 0.5) / nc
        v = (float(np.sum(rr_g * patch)) / pm + 0.5) / nr
        px = x0 + u * cw
        py = y0 + v * ch
        if any(abs(px - p["xy"][0]) < min_sep_x and abs(py - p["xy"][1]) < min_sep_y for p in peaks):
            continue
        peaks.append({"xy": [round(px, 1), round(py, 1)], "score": round(pm, 6)})
        if len(peaks) >= max_peaks:
            break
    return peaks


def _load_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for cand in (
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(cand, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def draw_tiled_grid(img: Image.Image, *, rows: int, cols: int, max_side: int = 1600) -> Image.Image:
    ow, oh = img.size
    if max(ow, oh) > max_side:
        sc = max_side / float(max(ow, oh))
        canvas = img.resize(
            (max(1, round(ow * sc)), max(1, round(oh * sc))),
            Image.Resampling.LANCZOS,
        ).convert("RGBA")
    else:
        canvas = img.copy().convert("RGBA")
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    w, h = canvas.size
    for c in range(1, cols):
        x = round(w * c / float(cols))
        draw.line([(x, 0), (x, h)], fill=(0, 0, 0, 210), width=5)
        draw.line([(x, 0), (x, h)], fill=(0, 235, 255, 240), width=2)
    for r in range(1, rows):
        y = round(h * r / float(rows))
        draw.line([(0, y), (w, y)], fill=(0, 0, 0, 210), width=5)
        draw.line([(0, y), (w, y)], fill=(0, 235, 255, 240), width=2)
    font = _load_font(max(20, min(32, round(min(w, h) * 0.030))))
    for r in range(rows):
        for c in range(cols):
            tag = f"<{r},{c}>"
            cx = round((c + 0.5) * w / float(cols))
            cy = round((r + 0.5) * h / float(rows))
            tb = draw.textbbox((0, 0), tag, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            pad_x, pad_y = 10, 6
            box = [cx - tw // 2 - pad_x, cy - th // 2 - pad_y, cx + tw // 2 + pad_x, cy + th // 2 + pad_y]
            draw.rounded_rectangle(box, radius=8, fill=(8, 12, 20, 205), outline=(0, 235, 255, 245), width=2)
            draw.text((box[0] + pad_x - tb[0], box[1] + pad_y - tb[1]), tag, fill=(255, 255, 255, 255), font=font)
    return Image.alpha_composite(canvas, overlay).convert("RGB")


def draw_context_boxes(
    rgb: Image.Image,
    boxes: list[tuple[int, int, int, int]],
    *,
    max_side: int = 1280,
    labels: list[str] | None = None,
) -> Image.Image:
    ow, oh = rgb.size
    sc = min(1.0, max_side / float(max(ow, oh)))
    canvas = (
        rgb.resize((max(1, round(ow * sc)), max(1, round(oh * sc))), Image.Resampling.LANCZOS)
        if sc < 1.0
        else rgb.copy()
    ).convert("RGB")
    draw = ImageDraw.Draw(canvas)
    font = _load_font(20)
    colors = [(0, 235, 255), (255, 0, 180), (80, 255, 110), (255, 200, 0)]
    for i, (x0, y0, x1, y1) in enumerate(boxes):
        sx0, sy0, sx1, sy1 = round(x0 * sc), round(y0 * sc), round(x1 * sc), round(y1 * sc)
        col = colors[i % len(colors)]
        draw.rectangle([sx0 - 1, sy0 - 1, sx1 + 1, sy1 + 1], outline=(0, 0, 0), width=5)
        draw.rectangle([sx0, sy0, sx1, sy1], outline=col, width=3)
        if labels and i < len(labels):
            lbl = labels[i]
            tb = draw.textbbox((0, 0), lbl, font=font)
            tw, th = tb[2] - tb[0], tb[3] - tb[1]
            lx = max(2, min(canvas.width - tw - 12, sx0))
            ly = max(2, sy0 - th - 10) if sy0 >= th + 12 else min(canvas.height - th - 8, sy0 + 4)
            draw.rectangle([lx, ly, lx + tw + 10, ly + th + 6], fill=col)
            draw.text((lx + 5 - tb[0], ly + 3 - tb[1]), lbl, fill=(0, 0, 0), font=font)
    return canvas


def render_labeled_crop(crop: Image.Image, title: str, max_side: int = 960) -> Image.Image:
    rgb = crop.convert("RGB")
    w, h = rgb.size
    if max(w, h) > max_side:
        sc = max_side / float(max(w, h))
        rgb = rgb.resize((max(1, round(w * sc)), max(1, round(h * sc))), Image.Resampling.LANCZOS)
    header_h = 34
    out = Image.new("RGB", (rgb.width, rgb.height + header_h), (12, 16, 26))
    out.paste(rgb, (0, header_h))
    draw = ImageDraw.Draw(out)
    font = _load_font(20)
    tb = draw.textbbox((0, 0), title, font=font)
    draw.line([(0, header_h - 1), (rgb.width, header_h - 1)], fill=(0, 235, 255), width=2)
    draw.text((12 - tb[0], (header_h - (tb[3] - tb[1])) / 2 - tb[1]), title, fill=(255, 255, 255), font=font)
    return out


def render_red_x_screen(rgb: Image.Image, excluded_boxes: list[tuple[int, int, int, int]]) -> Image.Image:
    canvas = rgb.convert("RGBA")
    overlay = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)
    for x0, y0, x1, y1 in excluded_boxes:
        draw.rectangle([x0, y0, x1, y1], fill=(15, 10, 12, 175), outline=(255, 45, 70, 255), width=6)
        draw.line([(x0, y0), (x1, y1)], fill=(255, 45, 70, 235), width=6)
        draw.line([(x0, y1), (x1, y0)], fill=(255, 45, 70, 235), width=6)
    return Image.alpha_composite(canvas, overlay).convert("RGB")
