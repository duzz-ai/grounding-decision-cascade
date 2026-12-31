#!/usr/bin/env python3
"""Run Grounding Decision Cascade on one or all GUI grounding benchmarks."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import statistics
import time
from pathlib import Path
from typing import Any

import httpx

from benchmarks.datasets import (
    ALL_DATASETS,
    DATASET_SUBDIRS,
    compute_official_score,
    eval_hit,
    load_benchmark,
    sample_stratified,
)
from grounding_decision_cascade import DecisionCascade, GeminiBackend, OpenRouterBackend


def _load_env_file(path: Path) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#") or "=" not in s:
            continue
        k, v = s.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _write_trace(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


async def run_suite(
    cascade: DecisionCascade,
    dataset: str,
    *,
    data_dir: Path | None,
    sample_n: int,
    seed: int,
    allow_refusal: bool,
    concurrency: int,
    out_path: Path,
) -> dict[str, Any]:
    ds_dir = (data_dir / DATASET_SUBDIRS[dataset]) if (data_dir and (data_dir / DATASET_SUBDIRS[dataset]).exists()) else data_dir
    records = load_benchmark(dataset, data_dir=ds_dir)
    if sample_n > 0:
        records = sample_stratified(records, n=sample_n, seed=seed)
    refusal = allow_refusal or dataset in ("osworld_g", "osworld_g_refined")

    sem = asyncio.Semaphore(concurrency)
    errors = 0
    t0 = time.perf_counter()
    limits = httpx.Limits(max_connections=concurrency * 4, max_keepalive_connections=concurrency * 2)

    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=30.0), limits=limits) as client:
        async def _one(rec: dict[str, Any]) -> dict[str, Any]:
            nonlocal errors
            async with sem:
                try:
                    res = await cascade.click(
                        rec["img_path"],
                        rec["instruction"],
                        client=client,
                        allow_refusal=refusal,
                    )
                    hit = eval_hit(rec, res.x, res.y, refused=res.refused)
                    s1_hit = eval_hit(rec, res.s1_xy[0], res.s1_xy[1], refused=False)
                    return {
                        "id": rec["id"],
                        "split": rec["split"],
                        "ui_type": rec["ui_type"],
                        "box_type": rec["box_type"],
                        "p_direct_s1": res.p_direct_s1,
                        "stopped_at_s1": res.stopped_at_s1,
                        "s1_xy": list(res.s1_xy),
                        "s1_hit": s1_hit,
                        "x": res.x,
                        "y": res.y,
                        "hit": hit,
                        "refused": res.refused,
                        "p_outside": res.p_outside,
                        "should_escalate": res.should_escalate,
                        "api_calls": res.api_calls,
                        "input_tokens": res.input_tokens,
                        "cost_usd": round(res.cost_usd, 6),
                        "e2e_ms": res.e2e_ms,
                    }
                except Exception as exc:  # noqa: BLE001
                    errors += 1
                    return {"id": rec["id"], "split": rec["split"], "error": str(exc), "hit": False}

        results = await asyncio.gather(*(_one(r) for r in records))

    ok = [r for r in results if "error" not in r]
    summary = {
        "model": cascade.backend.model,
        "dataset": dataset,
        "n_total": len(records),
        "n_ok": len(ok),
        "n_errors": errors,
        "official_acc_pct": compute_official_score(dataset, ok),
        "s1_stop_pct": round(100.0 * sum(1 for r in ok if r["stopped_at_s1"]) / max(1, len(ok)), 1),
        "avg_calls": round(statistics.mean(r["api_calls"] for r in ok), 2) if ok else 0.0,
        "p50_ms": round(statistics.median(r["e2e_ms"] for r in ok), 1) if ok else 0.0,
        "total_cost_usd": round(sum(r["cost_usd"] for r in ok), 4),
        "wall_s": round(time.perf_counter() - t0, 1),
    }
    _write_trace(out_path, {"summary": summary, "per_sample": results})
    print(json.dumps(summary, indent=2))
    return summary


async def main_async(args: argparse.Namespace) -> None:
    if args.env_file:
        _load_env_file(Path(args.env_file))

    if args.provider == "gemini":
        model = args.model or "gemini-decision-2"
        backend = GeminiBackend(model=model, config_path=args.config)
    else:
        model = args.model or "typesafe/jev-1.16"
        backend = OpenRouterBackend(model=model, config_path=args.config)

    cascade = DecisionCascade(backend)
    data_dir = Path(args.data_dir).expanduser() if args.data_dir else None
    suites = list(ALL_DATASETS) if args.dataset == "all" else [args.dataset]

    for ds in suites:
        if args.out_json and len(suites) == 1:
            out_path = Path(args.out_json)
        else:
            out_dir = Path(args.out_dir)
            out_path = out_dir / f"{ds}.json"
        await run_suite(
            cascade,
            ds,
            data_dir=data_dir,
            sample_n=args.sample_n,
            seed=args.seed,
            allow_refusal=args.allow_refusal,
            concurrency=args.concurrency,
            out_path=out_path,
        )


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate Grounding Decision Cascade on GUI benchmarks.")
    p.add_argument("--provider", choices=["gemini", "openrouter"], default="gemini")
    p.add_argument("--model", default="", help="Model ID (default: gemini-decision-2 or typesafe/jev-1.16)")
    p.add_argument("--config", type=Path, default=None, help="Optional custom models.json path")
    p.add_argument(
        "--dataset",
        required=True,
        choices=[*ALL_DATASETS, "all"],
        help="Single benchmark suite or 'all'",
    )
    p.add_argument("--sample-n", type=int, default=0, help="Optional stratified subsample size (0 = full suite)")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--allow-refusal", action="store_true")
    p.add_argument("--concurrency", type=int, default=8)
    p.add_argument("--data-dir", default="", help="Dataset root directory (or set GDC_DATA_DIR)")
    p.add_argument("--env-file", default="", help="Optional .env file with API keys")
    p.add_argument("--out-json", default="", help="Output JSON file path for a single suite")
    p.add_argument("--out-dir", default="outputs", help="Output directory when running multiple suites")
    asyncio.run(main_async(p.parse_args()))


if __name__ == "__main__":
    main()
