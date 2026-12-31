#!/usr/bin/env python3
"""Zero-dependency stdlib verifier for all bundled Decision Cascade benchmark traces.

Independently recomputes every headline accuracy, 1-call share, escalation rate,
call count, and API cost across all 4 decision models x 6 official suites
(52,216 clicks, 0 errors) directly from `results/traces/<model>/<suite>.json`.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
TRACES_DIR = ROOT / "results" / "traces"

MODELS: list[tuple[str, str]] = [
    ("gemini-decision-2", "google/gemini-decision-2"),
    ("jev-1.16", "typesafe/jev-1.16"),
    ("d1.3-ultra", "liquid/d1.3-ultra"),
    ("pplx-decider-v1.2", "perplexity/pplx-decider-v1.2"),
]

SUITES: list[tuple[str, str, int]] = [
    ("screenspot_v2", "ScreenSpot-v2", 1272),
    ("mmbench_gui_l2", "MMBench-GUI L2", 3594),
    ("screenspot_pro", "ScreenSpot-Pro", 1581),
    ("osworld_g_refined", "OSWorld-G Ref", 564),
    ("osworld_g", "OSWorld-G Orig", 564),
    ("ui_vision", "UI-Vision Elem", 5479),
]

FIVE_BENCH_KEYS = ("screenspot_v2", "mmbench_gui_l2", "screenspot_pro", "osworld_g_refined", "ui_vision")
NON_REFUSAL_KEYS = ("screenspot_v2", "mmbench_gui_l2", "screenspot_pro", "ui_vision")


def _pct(num: int, den: int) -> float:
    return round(100.0 * num / max(1, den), 2)


def _official_score(dataset: str, rows: list[dict[str, Any]]) -> float:
    if dataset == "mmbench_gui_l2":
        basic = [r for r in rows if r["split"] == "basic"]
        adv = [r for r in rows if r["split"] == "advanced"]
        return round((_pct(sum(r["hit"] for r in basic), len(basic)) + _pct(sum(r["hit"] for r in adv), len(adv))) / 2.0, 2)
    if dataset == "ui_vision":
        splits = [[r for r in rows if r["split"] == s] for s in ("basic", "functional", "spatial")]
        return round(statistics.mean(_pct(sum(r["hit"] for r in v), len(v)) for v in splits), 2)
    return _pct(sum(r["hit"] for r in rows), len(rows))


def audit_model(folder: str, label: str, *, show_escalation: bool) -> dict[str, Any]:
    mdir = TRACES_DIR / folder
    print(f"=== {label} (13,054 TARGETS) ===")
    scores: dict[str, float] = {}
    total_n = 0
    total_cost = 0.0
    esc_dn = esc_dh = esc_en = esc_eh = 0

    for key, title, exp_n in SUITES:
        path = mdir / f"{key}.json"
        rows: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))["per_sample"]
        assert len(rows) == exp_n and len({r["id"] for r in rows}) == exp_n, f"{folder}/{key}: bad row count"
        assert all("error" not in r for r in rows), f"{folder}/{key}: found error rows"

        acc = _official_score(key, rows)
        s1_pct = round(100.0 * sum(1 for r in rows if r["stopped_at_s1"]) / len(rows), 1)
        avg_calls = statistics.mean(r["api_calls"] for r in rows)
        cost = sum(float(r["cost_usd"]) for r in rows)

        scores[key] = acc
        total_n += len(rows)
        total_cost += cost
        print(
            f"  {title:15s} (N={exp_n:5,d}): {acc:5.2f}% | "
            f"1-call={s1_pct:4.1f}% | calls={avg_calls:.2f} | ${cost:.2f}"
        )

        if show_escalation and key in NON_REFUSAL_KEYS:
            direct = [r for r in rows if not r["should_escalate"]]
            escalated = [r for r in rows if r["should_escalate"]]
            esc_dn += len(direct)
            esc_dh += sum(1 for r in direct if r["hit"])
            esc_en += len(escalated)
            esc_eh += sum(1 for r in escalated if r["hit"])

    overall = round(statistics.mean(scores[k] for k in FIVE_BENCH_KEYS), 2)
    cost_per_1k = total_cost / total_n * 1000.0
    print(f"-> Overall (5-Bench Avg): {overall:5.2f}% | cost=${total_cost:.2f} (${cost_per_1k:.2f} / 1k clicks)")
    if show_escalation:
        esc_tot = esc_dn + esc_en
        print(
            f"-> Confidence routing ({esc_tot:,d} non-refusal clicks): "
            f"direct {_pct(esc_dn, esc_tot):.1f}% ({_pct(esc_dh, esc_dn):.1f}% acc) | "
            f"escalate {_pct(esc_en, esc_tot):.1f}% ({_pct(esc_eh, esc_en):.1f}% raw acc)"
        )
    print()
    return {"label": label, "targets": total_n, "cost": total_cost, "overall": overall}


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit bundled Decision Cascade benchmark traces.")
    parser.add_argument(
        "--model",
        default="",
        help="Optional single model folder to audit (e.g. gemini-decision-2, jev-1.16, d1.3-ultra, pplx-decider-v1.2).",
    )
    args = parser.parse_args()

    selected = [(f, lbl) for f, lbl in MODELS if not args.model or args.model in (f, lbl)]
    if not selected:
        raise SystemExit(f"Unknown --model {args.model!r}; expected one of {[f for f, _ in MODELS]}")

    results = [audit_model(f, lbl, show_escalation=(f == "gemini-decision-2")) for f, lbl in selected]
    grand_n = sum(r["targets"] for r in results)
    grand_cost = sum(r["cost"] for r in results)
    print(
        f"ALL AUDITS PASSED: {grand_n:,d} targets verified across {len(results)} "
        f"model{'s' if len(results) != 1 else ''}, 0 errors, total cost=${grand_cost:.2f}"
    )


if __name__ == "__main__":
    main()
