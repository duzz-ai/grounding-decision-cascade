"""Thin async Decision Model transports (Google Native Decisions API & OpenRouter Decisions API)."""

from __future__ import annotations

import asyncio
import base64
import io
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

import httpx
from PIL import Image

from .config import ImageConfig, ModelConfig, resolve_model_config

GEMINI_DECISIONS_URL = "https://generativelanguage.googleapis.com/v1beta/decisions"
OPENROUTER_DECISIONS_URL = "https://openrouter.ai/api/v1/decisions"

_RES_MAX_SIDE = {"low": 512, "medium": 1024, "high": 1536, "ultra_high": 2048}
_RETRY_STATUSES = (429, 500, 502, 503, 504)


@dataclass(frozen=True, slots=True)
class TextBlock:
    text: str


@dataclass(frozen=True, slots=True)
class ImageBlock:
    image: Image.Image
    resolution: str = "high"  # "low" | "medium" | "high" | "ultra_high"
    max_side: int | None = None
    quality: int = 85


StateBlock = TextBlock | ImageBlock


@dataclass(slots=True)
class DecisionResponse:
    answers: dict[str, dict[str, Any]]
    input_tokens: int
    cost_usd: float
    model: str
    raw: dict[str, Any]


class DecisionBackend(Protocol):
    model: str
    config: ModelConfig

    async def decide(
        self,
        blocks: list[StateBlock],
        questions: dict[str, dict[str, Any]],
        client: httpx.AsyncClient,
    ) -> DecisionResponse: ...


def _encode_jpeg_b64(
    img: Image.Image,
    *,
    max_side: int | None = None,
    min_side: int | None = None,
    quality: int = 85,
) -> str:
    rgb = img if img.mode == "RGB" else img.convert("RGB")
    w, h = rgb.size
    if max_side and max(w, h) > max_side:
        sc = max_side / float(max(w, h))
        rgb = rgb.resize((max(1, round(w * sc)), max(1, round(h * sc))), Image.Resampling.LANCZOS)
        w, h = rgb.size
    if min_side and (w < min_side or h < min_side):
        if max_side is None or max(w, h) * (min_side / float(min(w, h))) <= max_side:
            sc = min_side / float(min(w, h))
            rgb = rgb.resize(
                (max(min_side, round(w * sc)), max(min_side, round(h * sc))),
                Image.Resampling.LANCZOS,
            )
        else:
            canvas = Image.new("RGB", (max(w, min_side), max(h, min_side)), (18, 20, 24))
            canvas.paste(rgb, (0, 0))
            rgb = canvas
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


async def _encode_image_blocks(blocks: list[StateBlock], img_cfg: ImageConfig) -> dict[int, str]:
    """Encode all `ImageBlock`s concurrently off the asyncio event loop."""
    tasks: list[tuple[int, Any]] = []
    for idx, blk in enumerate(blocks):
        if isinstance(blk, ImageBlock):
            req_max = blk.max_side if blk.max_side is not None else _RES_MAX_SIDE.get(blk.resolution, 1536)
            ms = min(req_max, img_cfg.max_side) if img_cfg.max_side else req_max
            qual = min(blk.quality, img_cfg.jpeg_quality)
            tasks.append(
                (
                    idx,
                    asyncio.to_thread(
                        _encode_jpeg_b64,
                        blk.image,
                        max_side=ms,
                        min_side=img_cfg.min_side,
                        quality=qual,
                    ),
                )
            )
    if not tasks:
        return {}
    encoded = await asyncio.gather(*(coro for _, coro in tasks))
    return {idx: b64 for (idx, _), b64 in zip(tasks, encoded, strict=True)}


async def _post_with_retries(
    client: httpx.AsyncClient,
    url: str,
    *,
    headers: dict[str, str],
    body: dict[str, Any],
    max_retries: int,
    label: str,
) -> dict[str, Any]:
    last_err = ""
    for attempt in range(max_retries):
        try:
            resp = await client.post(url, headers=headers, json=body)
            if resp.status_code in _RETRY_STATUSES:
                last_err = f"HTTP {resp.status_code}: {resp.text[:220]}"
                await asyncio.sleep(min(25.0, 1.5 * (2**attempt)))
                continue
            if resp.status_code != 200:
                raise RuntimeError(f"{label} HTTP {resp.status_code}: {resp.text[:300]}")
            return resp.json()
        except httpx.HTTPError as exc:
            last_err = str(exc)
            await asyncio.sleep(min(20.0, 1.5 * (2**attempt)))
    raise RuntimeError(f"{label} failed after {max_retries} retries: {last_err}")


class GeminiBackend:
    """Google Native Decisions API (`gemini-decision-2`)."""

    USD_PER_MTOK = 0.10

    def __init__(
        self,
        api_key: str | None = None,
        model: str = "gemini-decision-2",
        *,
        config: ModelConfig | None = None,
        config_path: str | Path | None = None,
        max_retries: int = 5,
    ) -> None:
        self.api_key = (api_key or os.environ.get("GOOGLE_API_KEY", "")).strip()
        if not self.api_key:
            raise ValueError("Missing GOOGLE_API_KEY for GeminiBackend")
        self.model = model
        self.config = config or resolve_model_config(model, config_path=config_path)
        self.max_retries = max_retries

    async def decide(
        self,
        blocks: list[StateBlock],
        questions: dict[str, dict[str, Any]],
        client: httpx.AsyncClient,
    ) -> DecisionResponse:
        b64_map = await _encode_image_blocks(blocks, self.config.image)
        wire_blocks: list[dict[str, Any]] = [
            {"type": "text", "text": blk.text}
            if isinstance(blk, TextBlock)
            else {
                "type": "image",
                "data": b64_map[i],
                "mime_type": "image/jpeg",
                "resolution": blk.resolution,
            }
            for i, blk in enumerate(blocks)
        ]
        payload = await _post_with_retries(
            client,
            GEMINI_DECISIONS_URL,
            headers={"x-goog-api-key": self.api_key, "Content-Type": "application/json"},
            body={"model": self.model, "input": wire_blocks, "questions": questions},
            max_retries=self.max_retries,
            label=f"Gemini Decisions [{self.model}]",
        )
        toks = int(payload.get("usage", {}).get("total_input_tokens", 0))
        return DecisionResponse(
            answers=payload.get("answers", {}),
            input_tokens=toks,
            cost_usd=toks * self.USD_PER_MTOK / 1e6,
            model=self.model,
            raw=payload,
        )


class OpenRouterBackend:
    """OpenRouter Decisions API (`POST /api/v1/decisions`) for any multimodal decision model."""

    def __init__(
        self,
        model: str,
        api_key: str | None = None,
        *,
        config: ModelConfig | None = None,
        config_path: str | Path | None = None,
        max_retries: int = 6,
    ) -> None:
        self.api_key = (api_key or os.environ.get("OPENROUTER_API_KEY", "")).strip()
        if not self.api_key:
            raise ValueError("Missing OPENROUTER_API_KEY for OpenRouterBackend")
        self.model = model
        self.config = config or resolve_model_config(model, config_path=config_path)
        self.max_retries = max_retries

    async def decide(
        self,
        blocks: list[StateBlock],
        questions: dict[str, dict[str, Any]],
        client: httpx.AsyncClient,
    ) -> DecisionResponse:
        b64_map = await _encode_image_blocks(blocks, self.config.image)
        state_parts: list[Any] = [
            blk.text
            if isinstance(blk, TextBlock)
            else {
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/jpeg;base64,{b64_map[i]}",
                    "detail": "low" if blk.resolution == "low" else "high",
                },
            }
            for i, blk in enumerate(blocks)
        ]
        payload = await _post_with_retries(
            client,
            OPENROUTER_DECISIONS_URL,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            body={"model": self.model, "state": state_parts, "questions": questions},
            max_retries=self.max_retries,
            label=f"OpenRouter Decisions [{self.model}]",
        )
        usage = payload.get("usage") or {}
        toks = int(usage.get("input_tokens") or usage.get("total_input_tokens") or 0)
        cost = float(usage.get("cost") or 0.0)
        return DecisionResponse(
            answers=payload.get("answers", {}),
            input_tokens=toks,
            cost_usd=cost,
            model=payload.get("model", self.model),
            raw=payload,
        )
