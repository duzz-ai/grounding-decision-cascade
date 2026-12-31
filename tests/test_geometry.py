"""Tests for strip decoding, aspect-aware geometry, and benchmark evaluators."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from benchmarks.datasets import (
    compute_official_score,
    default_data_dir,
    eval_hit,
    is_point_in_polygon,
)
from grounding_decision_cascade.geometry import (
    axis_center_top3,
    choose_s1_layout,
    compute_dynamic_crop_box,
    strip_options,
)


def test_strip_options_deterministic_and_complete() -> None:
    c_desc, c_idx = strip_options("col", 64)
    r_desc, r_idx = strip_options("row", 64)
    assert len(c_desc) == 64 and len(r_desc) == 64
    assert sorted(c_idx.values()) == list(range(64))
    assert sorted(r_idx.values()) == list(range(64))
    assert all(k.startswith("v") for k in c_desc)
    assert all(k.startswith("h") for k in r_desc)


def test_dynamic_s1_layout_across_form_factors() -> None:
    assert choose_s1_layout(1080, 2400) == (False, 1, 1)  # phone
    assert choose_s1_layout(1920, 1080) == (False, 1, 1)  # 1080p web/desktop
    assert choose_s1_layout(2560, 1440) == (False, 1, 1)  # QHD
    assert choose_s1_layout(3840, 2160) == (True, 2, 2)   # 4K desktop
    assert choose_s1_layout(3840, 1080) == (True, 4, 1)   # ultrawide
    assert choose_s1_layout(1280, 2856) == (True, 1, 2)   # tall high-res portrait


def test_dynamic_crop_preserves_mobile_width_and_desktop_zoom() -> None:
    mx0, my0, mx1, my1 = compute_dynamic_crop_box(540, 1200, 1080, 2400, confident=True)
    assert (mx1 - mx0) >= 860
    assert 0.8 <= (mx1 - mx0) / (my1 - my0) <= 1.35

    sx0, sy0, sx1, sy1 = compute_dynamic_crop_box(480, 270, 960, 540, confident=True)
    assert (sx1 - sx0) >= 460 and (sy1 - sy0) >= 320

    dx0, dy0, dx1, dy1 = compute_dynamic_crop_box(1920, 1080, 3840, 2160, confident=True)
    assert 640 <= (dx1 - dx0) <= 660
    assert 470 <= (dy1 - dy0) <= 480


def test_axis_center_top3() -> None:
    vec = [0.0] * 64
    vec[31] = 0.5
    vec[32] = 0.5
    assert 495.0 <= axis_center_top3(vec) <= 505.0


def test_official_evaluators_and_scoring() -> None:
    square = [10.0, 10.0, 50.0, 10.0, 50.0, 50.0, 10.0, 50.0]
    assert is_point_in_polygon((30.0, 30.0), square)
    assert not is_point_in_polygon((5.0, 30.0), square)

    assert eval_hit({"box_type": "bbox", "gt_xyxy": [10, 20, 30, 40]}, 10, 40)
    assert not eval_hit({"box_type": "bbox", "gt_xyxy": [10, 20, 30, 40]}, 31, 40)
    assert eval_hit({"box_type": "refusal"}, -1, -1, refused=True)
    assert not eval_hit({"box_type": "refusal"}, 50, 50, refused=False)
    assert not eval_hit({"box_type": "bbox", "gt_xyxy": [0, 0, 100, 100]}, -1, -1, refused=True)

    mmb_rows = [
        {"split": "basic", "hit": True},
        {"split": "basic", "hit": True},
        {"split": "advanced", "hit": False},
    ]
    assert compute_official_score("mmbench_gui_l2", mmb_rows) == 50.0


def test_default_data_dir_env_resolution(monkeypatch: Any) -> None:
    for var in ("GDC_DATA_DIR", "DUZZ_DATA_DIR", "GDC_SCREENSPOT_PRO_DIR", "DUZZ_SCREENSPOT_PRO_DIR"):
        monkeypatch.delenv(var, raising=False)
    assert default_data_dir("screenspot_pro") == Path("data/screenspot_pro")
    assert default_data_dir("osworld_g_refined") == Path("data/osworld_g")

    monkeypatch.setenv("GDC_DATA_DIR", "/tmp/gui-benchmarks")
    assert default_data_dir("screenspot_pro") == Path("/tmp/gui-benchmarks/screenspot_pro")

    monkeypatch.setenv("GDC_SCREENSPOT_PRO_DIR", "/tmp/sspro-custom")
    assert default_data_dir("screenspot_pro") == Path("/tmp/sspro-custom")
