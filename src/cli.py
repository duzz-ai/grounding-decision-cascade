"""Minimal CLI entrypoint for running a single GUI grounding click."""

from __future__ import annotations

import argparse
import asyncio
import json
from dataclasses import asdict
from pathlib import Path

from .backends import GeminiBackend, OpenRouterBackend
from .cascade import DecisionCascade


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="gdc",
        description="Grounding Decision Cascade CLI.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_click = sub.add_parser("click", help="Predict a click coordinate for a screenshot and instruction.")
    p_click.add_argument("image", type=Path, help="Path to screenshot image (PNG/JPEG).")
    p_click.add_argument("instruction", help="Target UI element instruction.")
    p_click.add_argument("--provider", choices=["gemini", "openrouter"], default="gemini")
    p_click.add_argument("--model", default="", help="Model ID (defaults to gemini-decision-2 or typesafe/jev-1.16).")
    p_click.add_argument("--config", type=Path, default=None, help="Optional custom models.json path.")
    p_click.add_argument("--allow-refusal", action="store_true", help="Enable refusal detection for absent targets.")
    p_click.add_argument("--json", action="store_true", dest="as_json", help="Print full structured JSON result.")
    return parser


def main(argv: list[str] | None = None) -> None:
    args = _build_parser().parse_args(argv)
    if args.command == "click":
        if args.provider == "gemini":
            model = args.model or "gemini-decision-2"
            backend = GeminiBackend(model=model, config_path=args.config)
        else:
            model = args.model or "typesafe/jev-1.16"
            backend = OpenRouterBackend(model=model, config_path=args.config)

        cascade = DecisionCascade(backend)
        res = asyncio.run(cascade.click(args.image, args.instruction, allow_refusal=args.allow_refusal))
        if args.as_json:
            print(json.dumps(asdict(res), indent=2))
            return

        if res.refused:
            print(f"REFUSED (p_absent={res.p_absent_s2:.2f}, calls={res.api_calls}, ${res.cost_usd:.4f})")
            return
        stage = "1-call" if res.stopped_at_s1 else "2-stage"
        esc = " [ESCALATE TO VLM]" if res.should_escalate else ""
        print(
            f"Click ({res.x:.1f}, {res.y:.1f}) [{stage}{esc}] "
            f"conf={res.confidence:.2f} calls={res.api_calls} {res.e2e_ms:.0f}ms ${res.cost_usd:.4f}"
        )


if __name__ == "__main__":
    main()
