"""End-to-end mocked tests for DecisionCascade, dynamic gating, escalation, refusal, and trace audit."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from grounding_decision_cascade import (
    DecisionCascade,
    DecisionResponse,
    ImageBlock,
    ModelConfig,
    StateBlock,
    resolve_model_config,
)
from grounding_decision_cascade.geometry import strip_options


def _strip_key_for_index(axis: str, n: int, target_idx: int) -> str:
    _, to_index = strip_options(axis, n)
    for k, idx in to_index.items():
        if idx == target_idx:
            return k
    raise AssertionError(target_idx)


class _FakeBackend:
    """Zero-network test backend recording the exact payloads sent at each cascade stage."""

    def __init__(
        self,
        model: str,
        config: ModelConfig | None = None,
        *,
        p_direct: float = 0.0,
        p_outside: float = 0.02,
        p_absent: float = 0.0,
    ) -> None:
        self.model = model
        self.config = config or resolve_model_config(model)
        self.p_direct = p_direct
        self.p_outside = p_outside
        self.p_absent = p_absent
        self.calls: list[tuple[list[StateBlock], dict[str, dict[str, Any]]]] = []

    async def decide(
        self,
        blocks: list[StateBlock],
        questions: dict[str, dict[str, Any]],
        client: httpx.AsyncClient,
    ) -> DecisionResponse:
        del client
        self.calls.append((blocks, questions))
        answers: dict[str, dict[str, Any]] = {}
        if "part" in questions:
            answers["part"] = {"choice": "p0_0", "probabilities": {"p0_0": 0.96, "p0_1": 0.04}}
            for qk in questions:
                if qk.startswith("col_"):
                    k = _strip_key_for_index("col", 16, 4)
                    answers[qk] = {"choice": k, "probabilities": {k: 0.9}}
                elif qk.startswith("row_"):
                    k = _strip_key_for_index("row", 16, 4)
                    answers[qk] = {"choice": k, "probabilities": {k: 0.9}}
        else:
            n_s = len(questions["col"]["criteria"])
            kc = _strip_key_for_index("col", n_s, n_s // 2)
            kr = _strip_key_for_index("row", n_s, n_s // 2)
            answers["col"] = {"choice": kc, "probabilities": {kc: 0.85}, "confidence": 0.85}
            answers["row"] = {"choice": kr, "probabilities": {kr: 0.85}, "confidence": 0.85}
        if "s1_zoom" in questions:
            answers["s1_zoom"] = {
                "choice": "direct" if self.p_direct >= 0.5 else "zoom",
                "probabilities": {"direct": self.p_direct, "zoom": round(1.0 - self.p_direct, 4)},
            }
        if "present" in questions:
            answers["present"] = {
                "choice": "outside" if self.p_outside >= 0.5 else "inside",
                "probabilities": {"inside": round(1.0 - self.p_outside, 4), "outside": self.p_outside},
            }
        if "outside_dir" in questions:
            answers["outside_dir"] = {"choice": "inside", "probabilities": {"inside": 0.98}}
        if "exists_s1" in questions:
            answers["exists_s1"] = {
                "choice": "absent" if self.p_absent >= 0.5 else "present",
                "probabilities": {"present": round(1.0 - self.p_absent, 4), "absent": self.p_absent},
            }
        if "exists_s2" in questions:
            answers["exists_s2"] = {
                "choice": "absent" if self.p_absent >= 0.5 else "present",
                "probabilities": {"present": round(1.0 - self.p_absent, 4), "absent": self.p_absent},
            }
        return DecisionResponse(answers=answers, input_tokens=500, cost_usd=0.0005, model=self.model, raw={})


def test_dynamic_s1_early_stop_and_zoom_fallback() -> None:
    img = Image.new("RGB", (1920, 1080), (240, 240, 240))

    # High p_direct -> stops cleanly at Stage 1 in 1 API call
    b_fast = _FakeBackend("typesafe/jev-1.16", p_direct=0.92)
    res_fast = asyncio.run(DecisionCascade(b_fast).click(img, "Click Save"))
    assert res_fast.api_calls == 1
    assert res_fast.stopped_at_s1 is True
    assert res_fast.p_direct_s1 == 0.92
    assert res_fast.should_escalate is False
    assert (res_fast.x, res_fast.y) == res_fast.s1_xy

    # Low p_direct -> automatically zooms into Stage 2
    b_zoom = _FakeBackend("typesafe/jev-1.16", p_direct=0.12)
    res_zoom = asyncio.run(DecisionCascade(b_zoom).click(img, "Click tiny icon"))
    assert res_zoom.api_calls == 2
    assert res_zoom.stopped_at_s1 is False
    assert res_zoom.p_direct_s1 == 0.12


def test_cascade_respects_model_stage2_modes_and_strips() -> None:
    img = Image.new("RGB", (1920, 1080), (240, 240, 240))

    # Overview profile (gemini-decision-2) sends 2 images and 64 strips in Stage 2
    b_gem = _FakeBackend("gemini-decision-2", p_direct=0.10)
    res_gem = asyncio.run(DecisionCascade(b_gem).click(img, "Click Save"))
    assert res_gem.api_calls == 2 and not res_gem.should_escalate
    assert len([blk for blk in b_gem.calls[1][0] if isinstance(blk, ImageBlock)]) == 2
    assert len(b_gem.calls[1][1]["col"]["criteria"]) == 64

    # Single-crop profile (liquid/d1.3-ultra) sends 1 image and 32 strips in Stage 2
    b_liq = _FakeBackend("liquid/d1.3-ultra", p_direct=0.10)
    res_liq = asyncio.run(DecisionCascade(b_liq).click(img, "Click Save"))
    assert res_liq.api_calls == 2
    assert len([blk for blk in b_liq.calls[1][0] if isinstance(blk, ImageBlock)]) == 1
    assert len(b_liq.calls[1][1]["col"]["criteria"]) == 32


def test_4k_tiled_flow_escalation_and_refusal() -> None:
    img_4k = Image.new("RGB", (3840, 2160), (235, 235, 235))
    b_4k = _FakeBackend("gemini-decision-2", p_direct=0.05)
    res_4k = asyncio.run(DecisionCascade(b_4k).click(img_4k, "Click Export"))
    assert res_4k.s1_mode == "tiled_2x2"
    assert res_4k.api_calls == 2
    assert 0 <= res_4k.x < 3840 and 0 <= res_4k.y < 2160

    # Moderate p_outside triggers VLM escalation flag cleanly
    b_esc = _FakeBackend("gemini-decision-2", p_direct=0.05, p_outside=0.22)
    res_esc = asyncio.run(DecisionCascade(b_esc).click(img_4k, "Click ambiguous button"))
    assert res_esc.should_escalate is True

    # Absent target refuses cleanly when allow_refusal=True
    b_ref = _FakeBackend("gemini-decision-2", p_direct=0.90, p_absent=0.92)
    res_ref = asyncio.run(DecisionCascade(b_ref).click(img_4k, "Click nonexistent widget", allow_refusal=True))
    assert res_ref.refused is True
    assert (res_ref.x, res_ref.y) == (-1.0, -1.0)
    assert res_ref.api_calls == 1


def test_audit_script_verifies_all_traces() -> None:
    root = Path(__file__).resolve().parent.parent
    out = subprocess.check_output([sys.executable, str(root / "scripts/audit.py")], text=True)
    assert "ALL AUDITS PASSED: 52,216 targets verified across 4 models, 0 errors" in out
