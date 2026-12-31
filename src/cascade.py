"""Dynamic probabilistic GUI grounding cascade powered by decision models.

Stage 1 scores vertical P(x) and horizontal P(y) strips plus a free KV-cached
`direct` vs `zoom` check on a single image prefill. Confident targets finish
immediately in one call; small or dense targets automatically zoom into Stage 2
with an aspect-aware crop and calibrated escalation check.
"""

from __future__ import annotations

import asyncio
import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from .backends import DecisionBackend
from .config import ModelConfig, resolve_model_config
from .geometry import (
    SCALE,
    axis_center_top3,
    choose_s1_layout,
    compute_dynamic_crop_box,
    decode_strip_vec,
    draw_context_boxes,
    extract_2d_peaks,
    render_labeled_crop,
    render_red_x_screen,
)
from .prompts import (
    build_peak_select,
    build_s1_global,
    build_s1_tiled,
    build_s2_single_crop,
    build_s2_with_overview,
)


@dataclass(slots=True)
class ClickResult:
    """Structured output of a single grounding call."""

    x: float
    y: float
    confidence: float
    should_escalate: bool
    refused: bool
    stopped_at_s1: bool
    s1_xy: tuple[float, float]
    s1_confidence: float
    p_direct_s1: float
    s2_crop: tuple[int, int, int, int]
    s1_mode: str
    used_peak_select: bool
    used_rescue: bool
    p_outside: float
    p_absent_s1: float
    p_absent_s2: float
    api_calls: int
    input_tokens: int
    cost_usd: float
    s1_ms: float
    e2e_ms: float
    s1_col_probs: list[float] = field(default_factory=list)
    s1_row_probs: list[float] = field(default_factory=list)
    s2_col_probs: list[float] = field(default_factory=list)
    s2_row_probs: list[float] = field(default_factory=list)


class DecisionCascade:
    """Dynamic 1-call / 2-stage probabilistic GUI grounder backed by any `DecisionBackend`."""

    def __init__(
        self,
        backend: DecisionBackend,
        *,
        config: ModelConfig | None = None,
    ) -> None:
        self.backend = backend
        self.config = config or getattr(backend, "config", None) or resolve_model_config(backend.model)

    def _build_s2_payload(
        self,
        rgb: Image.Image,
        instruction: str,
        raw_box: tuple[int, int, int, int],
        *,
        use_overview: bool,
        allow_refusal: bool,
    ) -> tuple[list[Any], dict[str, dict[str, Any]]]:
        crop_img = rgb.crop(raw_box)
        if use_overview:
            overview = draw_context_boxes(rgb, [raw_box], max_side=1280)
            return build_s2_with_overview(
                rgb,
                overview,
                crop_img,
                instruction,
                n_strips=self.config.n_strips,
                allow_refusal=allow_refusal,
            )
        return build_s2_single_crop(
            rgb,
            crop_img,
            instruction,
            n_strips=self.config.n_strips,
            allow_refusal=allow_refusal,
        )

    async def _select_best_crop(
        self,
        rgb: Image.Image,
        instruction: str,
        bounds: list[tuple[int, int, int, int]],
        client: httpx.AsyncClient,
    ) -> tuple[int, int, float]:
        max_imgs = self.config.image.max_images
        if max_imgs is not None and len(bounds) > max_imgs - 1:
            bounds = bounds[: max(1, max_imgs - 1)]
        letters = ["A", "B", "C", "D"][: len(bounds)]
        overview, *crops = await asyncio.gather(
            asyncio.to_thread(draw_context_boxes, rgb, bounds, max_side=1280, labels=letters),
            *(
                asyncio.to_thread(render_labeled_crop, rgb.crop(b), f"Region {let}", 960)
                for b, let in zip(bounds, letters, strict=True)
            ),
        )
        blocks, questions = build_peak_select(overview, crops, letters, instruction)
        resp = await self.backend.decide(blocks, questions, client)
        ans = resp.answers.get("pick", {})
        probs = ans.get("probabilities") or {}
        if probs:
            best = max(letters, key=lambda ch: float(probs.get(ch, 0.0)))
        else:
            best = ans.get("choice", letters[0])
            if best not in letters:
                best = letters[0]
        return letters.index(best), resp.input_tokens, resp.cost_usd

    async def _red_x_relocate(
        self,
        rgb: Image.Image,
        instruction: str,
        excluded_boxes: list[tuple[int, int, int, int]],
        client: httpx.AsyncClient,
    ) -> tuple[list[tuple[float, float, float]], int, float]:
        w, h = rgb.size
        masked = await asyncio.to_thread(render_red_x_screen, rgb, excluded_boxes)
        use_tiled, cols, rows = choose_s1_layout(w, h) if self.config.stage1_allow_tiled else (False, 1, 1)
        prefix = (
            "IMPORTANT: The darkened region(s) crossed out with a large RED X were ALREADY checked "
            "and DO NOT contain the target. You MUST locate the target OUTSIDE the red-X region(s). "
        )
        if use_tiled:
            blocks, qs, bounds = await asyncio.to_thread(
                build_s1_tiled,
                masked,
                instruction,
                cols=cols,
                rows=rows,
                allow_refusal=False,
                extra_prefix=prefix,
            )
            try:
                resp = await self.backend.decide(blocks, qs, client)
            except RuntimeError as exc:
                if "prohibited_content" in str(exc):
                    return [], 0, 0.0
                raise
            part_probs = {
                str(k): float(v)
                for k, v in (resp.answers.get("part", {}).get("probabilities") or {}).items()
            }
            if not part_probs and resp.answers.get("part", {}).get("choice"):
                part_probs = {str(resp.answers["part"]["choice"]): 1.0}
            peaks: list[tuple[float, float, float]] = []
            for pk, pprob in sorted(part_probs.items(), key=lambda kv: -kv[1]):
                if pk not in bounds:
                    continue
                r, c = map(int, pk[1:].split("_"))
                x0, y0, x1, y1 = bounds[pk]
                cv = decode_strip_vec(resp.answers.get(f"col_{r}_{c}", {}), "col", 16)
                rv = decode_strip_vec(resp.answers.get(f"row_{r}_{c}", {}), "row", 16)
                px = x0 + axis_center_top3(cv) * (x1 - x0) / SCALE
                py = y0 + axis_center_top3(rv) * (y1 - y0) / SCALE
                if any(ex0 <= px <= ex1 and ey0 <= py <= ey1 for ex0, ey0, ex1, ey1 in excluded_boxes):
                    continue
                peaks.append((px, py, pprob))
                if len(peaks) >= 3:
                    break
            return peaks, resp.input_tokens, resp.cost_usd

        blocks, qs = await asyncio.to_thread(
            build_s1_global,
            masked,
            instruction,
            n_strips=self.config.n_strips,
            allow_refusal=False,
            extra_prefix=prefix,
        )
        try:
            resp = await self.backend.decide(blocks, qs, client)
        except RuntimeError as exc:
            if "prohibited_content" in str(exc):
                return [], 0, 0.0
            raise
        wc = decode_strip_vec(resp.answers.get("col", {}), "col", self.config.n_strips)
        wr = decode_strip_vec(resp.answers.get("row", {}), "row", self.config.n_strips)
        cands = extract_2d_peaks(wc, wr, 0.0, 0.0, float(w), float(h), max_peaks=4, screen_w=w, screen_h=h)
        out = [
            (float(c["xy"][0]), float(c["xy"][1]), float(c["score"]))
            for c in cands
            if not any(ex0 <= c["xy"][0] <= ex1 and ey0 <= c["xy"][1] <= ey1 for ex0, ey0, ex1, ey1 in excluded_boxes)
        ]
        return out[:3], resp.input_tokens, resp.cost_usd

    async def click(
        self,
        image: Image.Image | str | Path,
        instruction: str,
        *,
        client: httpx.AsyncClient | None = None,
        allow_refusal: bool = False,
        s1_direct_thresh: float | None = None,
        capture_vectors: bool = False,
    ) -> ClickResult:
        own_client = client is None
        if own_client:
            client = httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=30.0))
        assert client is not None
        try:
            return await self._click_impl(
                image,
                instruction,
                client,
                allow_refusal=allow_refusal,
                s1_direct_thresh=s1_direct_thresh,
                capture_vectors=capture_vectors,
            )
        finally:
            if own_client:
                await client.aclose()

    async def _click_impl(
        self,
        image: Image.Image | str | Path,
        instruction: str,
        client: httpx.AsyncClient,
        *,
        allow_refusal: bool,
        s1_direct_thresh: float | None,
        capture_vectors: bool,
    ) -> ClickResult:
        t0 = time.perf_counter()
        cfg = self.config
        rgb = (
            (image if image.mode == "RGB" else image.convert("RGB"))
            if isinstance(image, Image.Image)
            else await asyncio.to_thread(lambda: Image.open(image).convert("RGB"))
        )
        w, h = rgb.size
        api_calls = 0
        total_tokens = 0
        total_cost = 0.0
        used_peak_select = False
        used_rescue = False
        p_absent_s1 = 0.0
        p_absent_s2 = 0.0
        p_direct_s1 = 0.0
        eff_s1_thresh = cfg.s1_direct_thresh if s1_direct_thresh is None else s1_direct_thresh
        enable_s1_direct = eff_s1_thresh is not None
        s1_col_v: list[float] = []
        s1_row_v: list[float] = []

        # --- Stage 1: Coarse Global or Dynamic Aspect-Aware Tiled Strips ---
        use_tiled, s1_cols, s1_rows = choose_s1_layout(w, h) if cfg.stage1_allow_tiled else (False, 1, 1)
        s1_resp = None
        s1_bounds: dict[str, tuple[int, int, int, int]] = {}
        if use_tiled:
            blocks, qs, s1_bounds = await asyncio.to_thread(
                build_s1_tiled,
                rgb,
                instruction,
                cols=s1_cols,
                rows=s1_rows,
                allow_refusal=allow_refusal,
                enable_s1_direct_check=enable_s1_direct,
            )
            try:
                s1_resp = await self.backend.decide(blocks, qs, client)
            except RuntimeError as exc:
                if "prohibited_content" in str(exc):
                    use_tiled = False
                else:
                    raise

        if use_tiled and s1_resp is not None:
            api_calls += 1
            total_tokens += s1_resp.input_tokens
            total_cost += s1_resp.cost_usd
            ans = s1_resp.answers
            if enable_s1_direct and "s1_zoom" in ans:
                z_probs = ans["s1_zoom"].get("probabilities") or {}
                p_direct_s1 = float(
                    z_probs.get("direct", 1.0 if ans["s1_zoom"].get("choice") == "direct" else 0.0)
                )
            if allow_refusal and "exists_s1" in ans:
                p_absent_s1 = float((ans["exists_s1"].get("probabilities") or {}).get("absent", 0.0))
            part_probs = {
                str(k): float(v) for k, v in (ans.get("part", {}).get("probabilities") or {}).items()
            }
            if not part_probs and ans.get("part", {}).get("choice"):
                part_probs = {str(ans["part"]["choice"]): 1.0}
            ranked = sorted(part_probs.items(), key=lambda kv: -kv[1])
            candidates: list[dict[str, Any]] = []
            for pk, pprob in ranked:
                if pk not in s1_bounds:
                    continue
                r, c = map(int, pk[1:].split("_"))
                x0, y0, x1, y1 = s1_bounds[pk]
                cv = decode_strip_vec(ans.get(f"col_{r}_{c}", {}), "col", 16)
                rv = decode_strip_vec(ans.get(f"row_{r}_{c}", {}), "row", 16)
                cx = x0 + axis_center_top3(cv) * (x1 - x0) / SCALE
                cy = y0 + axis_center_top3(rv) * (y1 - y0) / SCALE
                candidates.append(
                    {"xy": [round(cx, 1), round(cy, 1)], "score": pprob, "conf": min(max(cv), max(rv))}
                )
            dedup: list[dict[str, Any]] = []
            for cand in candidates:
                if any(
                    abs(cand["xy"][0] - d["xy"][0]) < 0.12 * w
                    and abs(cand["xy"][1] - d["xy"][1]) < 0.14 * h
                    for d in dedup
                ):
                    continue
                dedup.append(cand)
            candidates = dedup or [{"xy": [w * 0.5, h * 0.5], "score": 0.0, "conf": 0.0}]
            s1_xy = (float(candidates[0]["xy"][0]), float(candidates[0]["xy"][1]))
            s1_top_part_prob = float(ranked[0][1]) if ranked else 1.0
            s1_conf = float(candidates[0]["conf"])
            s1_uncertain = (s1_top_part_prob < 0.85) or (s1_conf < 0.18)
            s1_mode = f"tiled_{s1_cols}x{s1_rows}"
        else:
            blocks, qs = await asyncio.to_thread(
                build_s1_global,
                rgb,
                instruction,
                n_strips=cfg.n_strips,
                allow_refusal=allow_refusal,
                enable_s1_direct_check=enable_s1_direct,
            )
            s1_resp = await self.backend.decide(blocks, qs, client)
            api_calls += 1
            total_tokens += s1_resp.input_tokens
            total_cost += s1_resp.cost_usd
            ans = s1_resp.answers
            if enable_s1_direct and "s1_zoom" in ans:
                z_probs = ans["s1_zoom"].get("probabilities") or {}
                p_direct_s1 = float(
                    z_probs.get("direct", 1.0 if ans["s1_zoom"].get("choice") == "direct" else 0.0)
                )
            if allow_refusal and "exists_s1" in ans:
                p_absent_s1 = float((ans["exists_s1"].get("probabilities") or {}).get("absent", 0.0))
            wc1 = decode_strip_vec(ans.get("col", {}), "col", cfg.n_strips)
            wr1 = decode_strip_vec(ans.get("row", {}), "row", cfg.n_strips)
            s1_col_v, s1_row_v = wc1, wr1
            s1_xy = (
                round(axis_center_top3(wc1) * w / SCALE, 1),
                round(axis_center_top3(wr1) * h / SCALE, 1),
            )
            c_conf = float(ans.get("col", {}).get("confidence") or max(wc1))
            r_conf = float(ans.get("row", {}).get("confidence") or max(wr1))
            s1_conf = min(c_conf, r_conf)
            s1_top_part_prob = 1.0
            candidates = extract_2d_peaks(wc1, wr1, 0.0, 0.0, float(w), float(h), max_peaks=4, screen_w=w, screen_h=h)
            if candidates:
                candidates[0]["xy"] = [s1_xy[0], s1_xy[1]]
            else:
                candidates = [{"xy": [s1_xy[0], s1_xy[1]], "score": s1_conf}]
            s1_uncertain = s1_conf < 0.16
            s1_mode = "global"

        s1_ms = (time.perf_counter() - t0) * 1000.0

        # Early refusal on clear absent targets
        if allow_refusal and p_absent_s1 >= 0.85:
            return ClickResult(
                x=-1.0,
                y=-1.0,
                confidence=round(p_absent_s1, 4),
                should_escalate=False,
                refused=True,
                stopped_at_s1=True,
                s1_xy=s1_xy,
                s1_confidence=round(s1_conf, 4),
                p_direct_s1=round(p_direct_s1, 4),
                s2_crop=(0, 0, w, h),
                s1_mode=s1_mode,
                used_peak_select=False,
                used_rescue=False,
                p_outside=1.0,
                p_absent_s1=round(p_absent_s1, 4),
                p_absent_s2=round(p_absent_s1, 4),
                api_calls=api_calls,
                input_tokens=total_tokens,
                cost_usd=total_cost,
                s1_ms=round(s1_ms, 1),
                e2e_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                s1_col_probs=s1_col_v if capture_vectors else [],
                s1_row_probs=s1_row_v if capture_vectors else [],
            )

        # Dynamic Stage-1 early exit on confident direct targets
        if (
            eff_s1_thresh is not None
            and p_direct_s1 >= eff_s1_thresh
            and not (allow_refusal and p_absent_s1 >= 0.35)
        ):
            return ClickResult(
                x=s1_xy[0],
                y=s1_xy[1],
                confidence=round(p_direct_s1, 4),
                should_escalate=False,
                refused=False,
                stopped_at_s1=True,
                s1_xy=s1_xy,
                s1_confidence=round(s1_conf, 4),
                p_direct_s1=round(p_direct_s1, 4),
                s2_crop=(0, 0, w, h),
                s1_mode=s1_mode,
                used_peak_select=False,
                used_rescue=False,
                p_outside=0.0,
                p_absent_s1=round(p_absent_s1, 4),
                p_absent_s2=round(p_absent_s1, 4),
                api_calls=api_calls,
                input_tokens=total_tokens,
                cost_usd=total_cost,
                s1_ms=round(s1_ms, 1),
                e2e_ms=round((time.perf_counter() - t0) * 1000.0, 1),
                s1_col_probs=s1_col_v if capture_vectors else [],
                s1_row_probs=s1_row_v if capture_vectors else [],
            )

        # --- Stage 2: Aspect-Aware Zoom + Calibrated Self-Check ---
        use_s2_overview = (
            True
            if cfg.stage2_mode == "overview"
            else (False if cfg.stage2_mode == "single_crop" else (use_tiled or s1_uncertain))
        )

        def _crop_box(cx: float, cy: float, *, confident: bool) -> tuple[int, int, int, int]:
            return compute_dynamic_crop_box(cx, cy, w, h, confident=confident, crop_scale=cfg.crop_scale)

        async def _run_s2(box: tuple[int, int, int, int]) -> dict[str, Any]:
            b_blocks, b_qs = await asyncio.to_thread(
                self._build_s2_payload,
                rgb,
                instruction,
                box,
                use_overview=use_s2_overview,
                allow_refusal=allow_refusal,
            )
            resp = await self.backend.decide(b_blocks, b_qs, client)
            a = resp.answers
            wc = decode_strip_vec(a.get("col", {}), "col", cfg.n_strips)
            wr = decode_strip_vec(a.get("row", {}), "row", cfg.n_strips)
            pres = a.get("present", {}).get("probabilities") or {}
            p_out = (
                float(pres.get("outside", 0.0))
                if pres
                else (1.0 if a.get("present", {}).get("choice") == "outside" else 0.0)
            )
            od = {str(k): float(v) for k, v in (a.get("outside_dir", {}).get("probabilities") or {}).items()}
            p_abs2 = float((a.get("exists_s2", {}).get("probabilities") or {}).get("absent", 0.0)) if allow_refusal else 0.0
            bx0, by0, bx1, by1 = box
            gx = round(max(0.0, min(float(w - 1), bx0 + axis_center_top3(wc) * (bx1 - bx0) / SCALE)), 1)
            gy = round(max(0.0, min(float(h - 1), by0 + axis_center_top3(wr) * (by1 - by0) / SCALE)), 1)
            return {
                "box": box,
                "xy": (gx, gy),
                "conf": min(max(wc), max(wr)),
                "wc": wc,
                "wr": wr,
                "p_outside": p_out,
                "od": od,
                "p_absent": p_abs2,
                "tokens": resp.input_tokens,
                "cost": resp.cost_usd,
            }

        want_ps = cfg.enable_peak_select and (
            (use_tiled and s1_top_part_prob < 0.90) or ((not use_tiled) and s1_conf < 0.14)
        )
        if want_ps and len(candidates) >= 2:
            used_peak_select = True
            cands_3 = candidates[:3]
            spec_k = min(2, len(cands_3))
            ps_bounds = [_crop_box(float(c["xy"][0]), float(c["xy"][1]), confident=False) for c in cands_3]
            spec_boxes = [
                _crop_box(float(cands_3[i]["xy"][0]), float(cands_3[i]["xy"][1]), confident=(not s1_uncertain))
                for i in range(spec_k)
            ]
            gathered = await asyncio.gather(
                self._select_best_crop(rgb, instruction, ps_bounds, client),
                *(_run_s2(b) for b in spec_boxes),
            )
            win_i, ps_toks, ps_cost = gathered[0]
            spec_res = list(gathered[1:])
            api_calls += 1 + spec_k
            total_tokens += ps_toks + sum(sr["tokens"] for sr in spec_res)
            total_cost += ps_cost + sum(sr["cost"] for sr in spec_res)
            if win_i < spec_k:
                s2_obj = spec_res[win_i]
            else:
                b_win = _crop_box(
                    float(cands_3[win_i]["xy"][0]),
                    float(cands_3[win_i]["xy"][1]),
                    confident=(not s1_uncertain),
                )
                s2_obj = await _run_s2(b_win)
                api_calls += 1
                total_tokens += s2_obj["tokens"]
                total_cost += s2_obj["cost"]
        else:
            b0 = _crop_box(s1_xy[0], s1_xy[1], confident=(not s1_uncertain))
            s2_obj = await _run_s2(b0)
            api_calls += 1
            total_tokens += s2_obj["tokens"]
            total_cost += s2_obj["cost"]

        p_outside = s2_obj["p_outside"]
        p_absent_s2 = s2_obj["p_absent"]

        # Rare Stage-2 self-verification relocation when target lies outside initial crop
        if (
            cfg.enable_rescue
            and p_outside >= cfg.present_rescue_thresh
            and not (allow_refusal and p_absent_s2 >= 0.75)
        ):
            bx0, by0, bx1, by1 = s2_obj["box"]
            cw, ch = bx1 - bx0, by1 - by0
            cx_o, cy_o = (bx0 + bx1) * 0.5, (by0 + by1) * 0.5
            od = s2_obj["od"]
            alt_peaks: list[tuple[float, float, float]] = []
            best_dir = max(("left", "right", "above", "below"), key=lambda d: od.get(d, 0.0))
            if od.get(best_dir, 0.0) >= 0.30:
                if best_dir == "left" and bx0 > 10:
                    alt_peaks.append((max(cw * 0.5, bx0 - cw * 0.40), cy_o, od[best_dir]))
                elif best_dir == "right" and bx1 < w - 10:
                    alt_peaks.append((min(w - cw * 0.5, bx1 + cw * 0.40), cy_o, od[best_dir]))
                elif best_dir == "above" and by0 > 10:
                    alt_peaks.append((cx_o, max(ch * 0.5, by0 - ch * 0.40), od[best_dir]))
                elif best_dir == "below" and by1 < h - 10:
                    alt_peaks.append((cx_o, min(h - ch * 0.5, by1 + ch * 0.40), od[best_dir]))
            if od.get("far", 0.0) >= 0.25 or p_outside >= 0.70 or not alt_peaks:
                rx_peaks, rx_toks, rx_cost = await self._red_x_relocate(rgb, instruction, [s2_obj["box"]], client)
                api_calls += 1
                total_tokens += rx_toks
                total_cost += rx_cost
                for rp in rx_peaks:
                    if not any(math.hypot(rp[0] - ax, rp[1] - ay) < 0.09 * max(w, h) for ax, ay, _ in alt_peaks):
                        alt_peaks.append(rp)
            for c in candidates:
                cx_c, cy_c = float(c["xy"][0]), float(c["xy"][1])
                if bx0 <= cx_c <= bx1 and by0 <= cy_c <= by1:
                    continue
                if any(math.hypot(cx_c - ax, cy_c - ay) < 0.10 * max(w, h) for ax, ay, _ in alt_peaks):
                    continue
                alt_peaks.append((cx_c, cy_c, float(c["score"])))
                if len(alt_peaks) >= 3:
                    break
            if alt_peaks:
                keep_orig = p_outside < 0.85
                choice_peaks = [(cx_o, cy_o, 0.5)] + alt_peaks[:3] if keep_orig else alt_peaks[:3]
                top_new = alt_peaks[0]
                b_new0 = compute_dynamic_crop_box(top_new[0], top_new[1], w, h, confident=False)
                if len(choice_peaks) < 2:
                    s2_obj = await _run_s2(b_new0)
                    api_calls += 1
                    total_tokens += s2_obj["tokens"]
                    total_cost += s2_obj["cost"]
                    used_rescue = True
                else:
                    c_bounds = [compute_dynamic_crop_box(px, py, w, h, confident=False) for px, py, _ in choice_peaks]
                    (win_i, ps_t, ps_c), s2_new0 = await asyncio.gather(
                        self._select_best_crop(rgb, instruction, c_bounds, client),
                        _run_s2(b_new0),
                    )
                    api_calls += 2
                    total_tokens += ps_t + s2_new0["tokens"]
                    total_cost += ps_c + s2_new0["cost"]
                    used_rescue = True
                    if not (keep_orig and win_i == 0):
                        new_idx = (win_i - 1) if keep_orig else win_i
                        if new_idx == 0:
                            s2_obj = s2_new0
                        else:
                            cp = alt_peaks[new_idx]
                            s2_obj = await _run_s2(compute_dynamic_crop_box(cp[0], cp[1], w, h, confident=False))
                            api_calls += 1
                            total_tokens += s2_obj["tokens"]
                            total_cost += s2_obj["cost"]
                p_outside = s2_obj["p_outside"]
                p_absent_s2 = s2_obj["p_absent"]

        refused = bool(
            allow_refusal and ((p_absent_s2 >= 0.50) or (p_absent_s1 >= 0.50 and p_absent_s2 >= 0.35))
        )
        gx, gy = (-1.0, -1.0) if refused else s2_obj["xy"]
        should_escalate = bool(used_peak_select or used_rescue or (p_outside >= cfg.escalation_p_outside))

        return ClickResult(
            x=gx,
            y=gy,
            confidence=round(float(s2_obj["conf"]), 4),
            should_escalate=should_escalate,
            refused=refused,
            stopped_at_s1=False,
            s1_xy=s1_xy,
            s1_confidence=round(s1_conf, 4),
            p_direct_s1=round(p_direct_s1, 4),
            s2_crop=s2_obj["box"],
            s1_mode=s1_mode,
            used_peak_select=used_peak_select,
            used_rescue=used_rescue,
            p_outside=round(p_outside, 4),
            p_absent_s1=round(p_absent_s1, 4),
            p_absent_s2=round(p_absent_s2, 4),
            api_calls=api_calls,
            input_tokens=total_tokens,
            cost_usd=total_cost,
            s1_ms=round(s1_ms, 1),
            e2e_ms=round((time.perf_counter() - t0) * 1000.0, 1),
            s1_col_probs=s1_col_v if capture_vectors else [],
            s1_row_probs=s1_row_v if capture_vectors else [],
            s2_col_probs=s2_obj["wc"] if capture_vectors else [],
            s2_row_probs=s2_obj["wr"] if capture_vectors else [],
        )
