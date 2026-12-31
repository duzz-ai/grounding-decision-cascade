"""Official benchmark loaders, exact evaluators, and stratified samplers for all 5 benchmarks."""

from __future__ import annotations

import collections
import json
import os
import random
import statistics
from pathlib import Path
from typing import Any

ALL_DATASETS: tuple[str, ...] = (
    "screenspot_v2",
    "mmbench_gui_l2",
    "screenspot_pro",
    "osworld_g_refined",
    "osworld_g",
    "ui_vision",
)

DATASET_SUBDIRS: dict[str, str] = {
    "screenspot_pro": "screenspot_pro",
    "screenspot_v2": "screenspot_v2",
    "osworld_g": "osworld_g",
    "osworld_g_refined": "osworld_g",
    "mmbench_gui_l2": "mmbench_gui",
    "ui_vision": "ui_vision",
}


def default_data_dir(dataset: str) -> Path:
    """Resolve dataset directory from `GDC_<DATASET>_DIR`, `GDC_DATA_DIR`, or `./data`."""
    if dataset not in DATASET_SUBDIRS:
        raise ValueError(f"Unknown dataset: {dataset}")
    for prefix in ("GDC", "DUZZ"):
        per_ds = os.environ.get(f"{prefix}_{dataset.upper()}_DIR", "").strip()
        if per_ds:
            return Path(per_ds).expanduser()
    base_str = (os.environ.get("GDC_DATA_DIR") or os.environ.get("DUZZ_DATA_DIR") or "data").strip()
    return Path(base_str).expanduser() / DATASET_SUBDIRS[dataset]


def is_point_in_polygon(point: tuple[float, float], polygon: list[float]) -> bool:
    """Exact ray-casting check matching xlang-ai/OSWorld-G/evaluation/eval.py."""
    x, y = point
    n = len(polygon) // 2
    inside = False
    j = n - 1
    for i in range(n):
        xi, yi = polygon[i * 2], polygon[i * 2 + 1]
        xj, yj = polygon[j * 2], polygon[j * 2 + 1]
        if (yi > y) != (yj > y) and x < (xj - xi) * (y - yi) / (yj - yi) + xi:
            inside = not inside
        j = i
    return inside


def eval_hit(rec: dict[str, Any], x: float, y: float, *, refused: bool = False) -> bool:
    btype = rec.get("box_type", "bbox")
    if btype == "refusal":
        return bool(refused)
    if refused:
        return False
    if btype == "polygon":
        return is_point_in_polygon((x, y), rec["polygon"])
    x0, y0, x1, y1 = rec["gt_xyxy"]
    return (x0 <= x <= x1) and (y0 <= y <= y1)


def compute_official_score(dataset: str, rows: list[dict[str, Any]]) -> float:
    """Compute the official headline metric for `dataset` over scored per-sample rows."""
    if not rows:
        return 0.0

    def _pct(items: list[dict[str, Any]]) -> float:
        return round(100.0 * sum(1 for r in items if r["hit"]) / max(1, len(items)), 2)

    if dataset == "mmbench_gui_l2":
        basic = [r for r in rows if r["split"] == "basic"]
        adv = [r for r in rows if r["split"] == "advanced"]
        if basic and adv:
            return round((_pct(basic) + _pct(adv)) / 2.0, 2)
    if dataset == "ui_vision":
        splits = [
            [r for r in rows if r["split"] == s]
            for s in ("basic", "functional", "spatial")
        ]
        non_empty = [v for v in splits if v]
        if non_empty:
            return round(statistics.mean(_pct(v) for v in non_empty), 2)
    return _pct(rows)


def load_benchmark(dataset: str, data_dir: Path | None = None) -> list[dict[str, Any]]:
    root = Path(data_dir).expanduser() if data_dir is not None else default_data_dir(dataset)
    if not root.exists():
        env_var = f"GDC_{dataset.upper()}_DIR"
        raise FileNotFoundError(
            f"Benchmark data directory for '{dataset}' not found: {root}. "
            f"Pass --data-dir, or set {env_var} or GDC_DATA_DIR."
        )
    records: list[dict[str, Any]] = []

    if dataset == "screenspot_pro":
        ann_dir = root / "annotations"
        img_dir = root / "images"
        for f in sorted(ann_dir.glob("*.json")):
            for it in json.loads(f.read_text()):
                x0, y0, x1, y1 = [float(v) for v in it["bbox"]]
                records.append(
                    {
                        "id": it["id"],
                        "dataset": dataset,
                        "split": it.get("group", "Other"),
                        "platform": it.get("platform", "desktop"),
                        "ui_type": str(it["ui_type"]).lower(),
                        "box_type": "bbox",
                        "instruction": it["instruction"],
                        "img_path": str(img_dir / it["img_filename"]),
                        "gt_xyxy": [x0, y0, x1, y1],
                    }
                )
    elif dataset == "screenspot_v2":
        img_dir = root / "screenspotv2_image"
        for plat, fn in [
            ("desktop", "screenspot_desktop_v2.json"),
            ("mobile", "screenspot_mobile_v2.json"),
            ("web", "screenspot_web_v2.json"),
        ]:
            for idx, it in enumerate(json.loads((root / fn).read_text())):
                x, y, bw, bh = [float(v) for v in it["bbox"]]
                records.append(
                    {
                        "id": f"ssv2_{plat}_{idx}",
                        "dataset": dataset,
                        "split": plat,
                        "platform": plat,
                        "ui_type": str(it["data_type"]).lower(),
                        "box_type": "bbox",
                        "instruction": it["instruction"],
                        "img_path": str(img_dir / it["img_filename"]),
                        "gt_xyxy": [x, y, x + bw, y + bh],
                    }
                )
    elif dataset in ("osworld_g", "osworld_g_refined"):
        fn = "OSWorld-G_refined.json" if dataset == "osworld_g_refined" else "OSWorld-G.json"
        for it in json.loads((root / fn).read_text()):
            btype = it["box_type"]
            coords = it["box_coordinates"]
            rec: dict[str, Any] = {
                "id": it["id"],
                "dataset": dataset,
                "split": btype,
                "platform": "linux",
                "ui_type": btype,
                "box_type": btype,
                "instruction": it["instruction"],
                "img_path": str(root / "images" / it["image_path"]),
            }
            if btype == "bbox":
                x, y, bw, bh = [float(v) for v in coords]
                rec["gt_xyxy"] = [x, y, x + bw, y + bh]
            elif btype == "polygon":
                rec["polygon"] = [float(v) for v in coords]
            else:
                rec["gt_xyxy"] = [0.0, 0.0, 0.0, 0.0]
            records.append(rec)
    elif dataset == "mmbench_gui_l2":
        for it in json.loads((root / "L2_annotations.json").read_text()):
            w, h = it["image_size"]
            x0, y0, x1, y1 = [float(v) for v in it["bbox"]]
            gt = [x0 * w, y0 * h, x1 * w, y1 * h] if max(x0, y0, x1, y1) <= 1.001 else [x0, y0, x1, y1]
            records.append(
                {
                    "id": f"mmb_l2_{it['index']}",
                    "dataset": dataset,
                    "split": it["grounding_type"],
                    "platform": it["platform"],
                    "ui_type": str(it["data_type"]).lower(),
                    "box_type": "bbox",
                    "instruction": it["instruction"],
                    "img_path": str(root / "offline_images" / it["platform"] / it["image_path"]),
                    "gt_xyxy": gt,
                }
            )
    elif dataset == "ui_vision":
        for split in ("basic", "functional", "spatial"):
            ann = root / "annotations/element_grounding" / f"element_grounding_{split}.json"
            for idx, it in enumerate(json.loads(ann.read_text())):
                x0, y0, x1, y1 = [float(v) for v in it["bbox"]]
                if x0 > x1:
                    x0, x1 = x1, x0
                if y0 > y1:
                    y0, y1 = y1, y0
                records.append(
                    {
                        "id": f"uiv_{split}_{idx}",
                        "dataset": dataset,
                        "split": split,
                        "platform": it.get("platform", "desktop"),
                        "ui_type": str(it.get("element_type", "icon")).lower(),
                        "box_type": "bbox",
                        "instruction": it["prompt_to_evaluate"],
                        "img_path": str(root / "images" / it["image_path"]),
                        "gt_xyxy": [x0, y0, x1, y1],
                    }
                )
    else:
        raise ValueError(f"Unknown dataset: {dataset}")
    return records


def sample_stratified(records: list[dict[str, Any]], n: int = 20, seed: int = 42) -> list[dict[str, Any]]:
    """Deterministically sample `n` records balanced evenly across `(split, ui_type)` strata."""
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = collections.defaultdict(list)
    for r in records:
        buckets[(str(r["split"]), str(r["ui_type"]))].append(r)
    keys = sorted(buckets.keys())
    for k in keys:
        rng.shuffle(buckets[k])
    chosen: list[dict[str, Any]] = []
    idx = 0
    while len(chosen) < n:
        progressed = False
        for k in keys:
            if idx < len(buckets[k]) and len(chosen) < n:
                chosen.append(buckets[k][idx])
                progressed = True
        if not progressed:
            break
        idx += 1
    return chosen
