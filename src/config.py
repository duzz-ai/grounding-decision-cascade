"""Declarative per-model configuration loaded from `configs/models.json`."""

from __future__ import annotations

import json
import sys
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal

Stage2Mode = Literal["overview", "single_crop", "auto"]


@dataclass(frozen=True, slots=True)
class ImageConfig:
    """Provider-enforced image sizing, JPEG quality, and image-count bounds."""

    min_side: int | None = None
    max_side: int | None = None
    jpeg_quality: int = 85
    max_images: int | None = None


@dataclass(frozen=True, slots=True)
class ModelConfig:
    """Per-model grounding and transport configuration resolved once at init."""

    name: str
    image: ImageConfig = ImageConfig()
    n_strips: int = 64
    stage1_allow_tiled: bool = True
    stage2_mode: Stage2Mode = "overview"
    crop_scale: float = 1.0
    s1_direct_thresh: float | None = 0.85
    enable_peak_select: bool = True
    enable_rescue: bool = True
    present_rescue_thresh: float = 0.30
    escalation_p_outside: float = 0.15

    @property
    def stage2_overview(self) -> bool:
        return self.stage2_mode == "overview"

    def with_overrides(self, **kwargs: object) -> ModelConfig:
        """Return a copy with selected fields overridden."""
        return replace(self, **kwargs)  # type: ignore[arg-type]


def _parse_model_config(raw: dict[str, Any]) -> ModelConfig:
    img_raw = raw.get("image") or {}
    img = ImageConfig(
        min_side=img_raw.get("min_side"),
        max_side=img_raw.get("max_side"),
        jpeg_quality=int(img_raw.get("jpeg_quality", 85)),
        max_images=img_raw.get("max_images"),
    )
    thresh = raw.get("s1_direct_thresh", 0.85)
    return ModelConfig(
        name=str(raw["name"]),
        image=img,
        n_strips=int(raw.get("n_strips", 64)),
        stage1_allow_tiled=bool(raw.get("stage1_allow_tiled", True)),
        stage2_mode=raw.get("stage2_mode", "overview"),
        crop_scale=float(raw.get("crop_scale", 1.0)),
        s1_direct_thresh=None if thresh is None else float(thresh),
        enable_peak_select=bool(raw.get("enable_peak_select", True)),
        enable_rescue=bool(raw.get("enable_rescue", True)),
        present_rescue_thresh=float(raw.get("present_rescue_thresh", 0.30)),
        escalation_p_outside=float(raw.get("escalation_p_outside", 0.15)),
    )


def default_config_path() -> Path:
    """Locate `configs/models.json` in a repo checkout or installed wheel data dir."""
    candidates = [
        Path(__file__).resolve().parent.parent / "configs" / "models.json",
        Path(sys.prefix) / "share" / "grounding_decision_cascade" / "models.json",
    ]
    for path in candidates:
        if path.is_file():
            return path
    raise FileNotFoundError(f"Could not locate models.json in: {', '.join(str(p) for p in candidates)}")


@lru_cache(maxsize=8)
def _load_cached(resolved_path: Path) -> tuple[ModelConfig, tuple[tuple[str, ModelConfig], ...]]:
    data = json.loads(resolved_path.read_text(encoding="utf-8"))
    default_cfg = _parse_model_config(data["default"])
    entries = tuple(
        (str(entry["match"]).strip().lower(), _parse_model_config(entry))
        for entry in data.get("models", [])
    )
    return default_cfg, entries


def load_model_configs(path: str | Path | None = None) -> tuple[ModelConfig, list[tuple[str, ModelConfig]]]:
    """Load `(default_config, [(match_pattern, config), ...])` from a JSON config file."""
    cfg_path = Path(path).expanduser().resolve() if path is not None else default_config_path()
    default_cfg, entries = _load_cached(cfg_path)
    return default_cfg, list(entries)


def resolve_model_config(model_id: str, *, config_path: str | Path | None = None) -> ModelConfig:
    """Resolve the best matching `ModelConfig` for `model_id` from JSON configuration."""
    default_cfg, entries = load_model_configs(config_path)
    needle = model_id.strip().lower()
    for pattern, cfg in entries:
        if pattern in needle:
            return cfg
    return default_cfg
