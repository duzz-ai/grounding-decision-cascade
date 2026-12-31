"""Tests for JSON model configuration loading and matching."""

from __future__ import annotations

import json
from pathlib import Path

from grounding_decision_cascade import (
    ImageConfig,
    ModelConfig,
    load_model_configs,
    resolve_model_config,
)


def test_default_models_json_resolves_verified_models() -> None:
    gem = resolve_model_config("gemini-decision-2")
    assert gem.stage2_overview is True
    assert gem.n_strips == 64
    assert gem.s1_direct_thresh == 0.85

    jev = resolve_model_config("typesafe/jev-1.16")
    assert jev.image.min_side == 320
    assert jev.n_strips == 32
    assert jev.stage2_overview is True

    liq = resolve_model_config("liquid/d1.3-ultra")
    assert liq.stage1_allow_tiled is False
    assert liq.stage2_overview is False
    assert liq.n_strips == 32
    assert liq.crop_scale == 1.35

    pplx = resolve_model_config("perplexity/pplx-decider-v1.2")
    assert pplx.stage1_allow_tiled is False
    assert pplx.stage2_overview is False
    assert pplx.n_strips == 32
    assert pplx.crop_scale == 1.50

    fallback = resolve_model_config("unknown/future-decider-1")
    assert fallback.name == "default"
    assert fallback.image.max_side == 1920


def test_custom_json_config_and_overrides(tmp_path: Path) -> None:
    cfg_file = tmp_path / "custom_models.json"
    cfg_file.write_text(
        json.dumps(
            {
                "default": {"name": "base", "n_strips": 64},
                "models": [
                    {
                        "match": "acme/decider",
                        "name": "acme/decider",
                        "image": {"min_side": 256, "max_side": 1280, "jpeg_quality": 80},
                        "n_strips": 32,
                        "stage2_mode": "single_crop",
                        "s1_direct_thresh": None,
                    }
                ],
            }
        ),
        encoding="utf-8",
    )
    default_cfg, entries = load_model_configs(cfg_file)
    assert default_cfg.name == "base" and len(entries) == 1

    resolved = resolve_model_config("acme/decider-v2", config_path=cfg_file)
    assert resolved == ModelConfig(
        name="acme/decider",
        image=ImageConfig(min_side=256, max_side=1280, jpeg_quality=80),
        n_strips=32,
        stage2_mode="single_crop",
        s1_direct_thresh=None,
    )
    tuned = resolved.with_overrides(s1_direct_thresh=0.90)
    assert tuned.s1_direct_thresh == 0.90 and resolved.s1_direct_thresh is None
