# grounding-decision-cascade

**Cheap, fast, calibrated GUI grounding using decision models.**

[**Read the blog post**](https://duzz.ai/blog/cheap-fast-calibrated-clicking-with-decision-models) · [How it works](#how-it-works) · [Benchmark results](#benchmark-results) · [Quickstart](#install--quickstart)

Instead of decoding `[x, y]` coordinates as text tokens, `grounding-decision-cascade` scores vertical (`P(x)`) and horizontal (`P(y)`) screen strips in parallel on a single image prefill. A free KV-cached self-check on Stage 1 decides automatically when to click immediately in one call vs. zoom 5x closer in Stage 2, while calibrated confidence flags uncertain steps for escalation to a stronger reasoning VLM.

---

## How It Works

Most GUI grounders are vision-language models that write `[x, y]` out as text. Here, a decision model answers two multiple-choice questions about one screenshot: which column holds the target, and which row? Multiplying the two answers gives a probability map of the screen, and its peak is the click.

![One screenshot, two parallel questions (columns and rows), a probability map, then a 5x zoom that lands on the yellow pen in Word.](assets/how-it-works.webp)

1. **Stage 1 (Coarse Map + Direct Gate):** Scores vertical `P(x)` and horizontal `P(y)` strips plus one free KV-cached binary self-check (`direct` vs. `zoom`) on a single image prefill. Clear targets execute immediately in 1 call; high-resolution screens (`>= 2800 px`) tile dynamically by aspect ratio (`2x2` for 4K, `4x1` for ultrawide, `1x2` for tall portrait).
2. **Stage 2 (Dynamic Zoom + Self-Check):** When Stage 1 requests a zoom, crops around the peak with aspect-aware geometry (preserving full button width on portrait mobile screens while zooming ~5x tighter on dense desktop icons), refines the strip map, and checks `P(outside crop)` for free on the same prefill.
3. **Calibrated VLM Escalation:** Sets `should_escalate=True` when Stage-2 uncertainty remains elevated, allowing your agent loop to delegate only ambiguous clicks to a reasoning VLM.

![Confident clicks, 80% of them, run directly at 87.3% accuracy. The uncertain 20% escalate to a reasoning VLM.](assets/confidence-escalation.webp)

---

## Install & Quickstart

Requires Python 3.11+ and `GOOGLE_API_KEY` (for `gemini-decision-2`) or `OPENROUTER_API_KEY` (for OpenRouter decision models).

```bash
uv sync
export GOOGLE_API_KEY="your-key"
```

### CLI

```bash
uv run gdc click screenshot.png "Click Save"
uv run gdc click screenshot.png "Click Save" --provider openrouter --model typesafe/jev-1.16 --json
```

<details>
<summary><strong>Python</strong></summary>

```python
import asyncio
from grounding_decision_cascade import DecisionCascade, GeminiBackend

async def main() -> None:
    cascade = DecisionCascade(GeminiBackend())
    res = await cascade.click("screenshot.png", "Click Save")
    if res.should_escalate:
        print(f"Uncertain (p_outside={res.p_outside:.2f}) -> escalate to reasoning VLM")
    else:
        stage = "1-call" if res.stopped_at_s1 else "2-stage"
        print(f"Click ({res.x:.0f}, {res.y:.0f}) [{stage}] in {res.api_calls} calls (${res.cost_usd:.4f})")

asyncio.run(main())
```

Swap in any multimodal decision model on OpenRouter in one line. Model-specific strip counts, image sizing, crop scale, and Stage-2 settings are loaded automatically from [configs/models.json](configs/models.json):

```python
from grounding_decision_cascade import DecisionCascade, OpenRouterBackend

cascade = DecisionCascade(OpenRouterBackend("typesafe/jev-1.16"))
# Also configured: "liquid/d1.3-ultra", "perplexity/pplx-decider-v1.2"
```

</details>

---

## Benchmark Results

Compared with the prior public `#1` on each benchmark (27B–72B vision-language models):

![gemini-decision-2 against the prior public #1: ScreenSpot-v2 96.5% vs 95.3%, MMBench-GUI L2 91.4% vs 91.3%, ScreenSpot-Pro 87.5% vs 87.3%, OSWorld-G Refined 84.9% vs 76.4%, UI-Vision 65.2% vs 54.7%.](assets/decision-vs-vlms.webp)

Full evaluation across 5 GUI grounding benchmarks (6 official suites, `13,054` targets per model, `52,216` total clicks, `0` errors) using each benchmark's official scoring metric:

| Benchmark | Prior `#1` | **`gemini-decision-2`** | **`typesafe/jev-1.16`** | **`liquid/d1.3-ultra`** | **`pplx-decider-v1.2`** |
|---|---:|---:|---:|---:|---:|
| [**ScreenSpot-v2**](https://huggingface.co/datasets/OS-Copilot/ScreenSpot-v2) *(1,272)* | `95.3%` *(UI-Venus-72B)* | **`96.5%`** | `95.9%` | `94.3%` | `93.2%` |
| [**MMBench-GUI L2**](https://github.com/open-compass/MMBench-GUI) *(3,594)* | `91.3%` *(MAI-UI-32B)* | **`91.4%`** | `89.0%` | `85.9%` | `82.3%` |
| [**ScreenSpot-Pro**](https://github.com/likaixin2000/ScreenSpot-Pro-GUI-Grounding) *(1,581)* | `87.3%` *(KV-Ground-V2)* | **`87.5%`** | `74.0%` | `67.7%` | `52.9%` |
| [**OSWorld-G Refined**](https://github.com/xlang-ai/OSWorld-G) *(564)* | `76.4%` *(UI-Venus-1.5-30B)* | **`84.9%`** | `77.3%` | `76.1%` | `64.5%` |
| [**OSWorld-G Original**](https://github.com/xlang-ai/OSWorld-G) *(564)* | `81.2%` *(GroundAnything)* | **`82.6%`** | `69.9%` | `69.2%` | `57.3%` |
| [**UI-Vision**](https://huggingface.co/datasets/ServiceNow/ui-vision) *(5,479)* | `54.7%`\* *(UI-Venus-1.5-30B)* | **`65.2%`** | `50.9%` | `54.3%` | `36.7%` |
| **Overall** *(5-Bench Avg)* | - | **`85.1%`** | **`77.4%`** | **`75.7%`** | **`66.0%`** |
| **Cost / 1,000 Clicks** | - | **`$1.37`** | **`$0.35`** | **`$0.19`** | **`$0.10`** |
| **Avg Latency (Mobile/Web)**[^1] | - | **`~1.5 s`** *(40% 1-call)* | **`0.64 s`** *(68% 1-call)* | **`0.91 s`** *(51% 1-call)* | **`1.05 s`** *(56% 1-call)* |

\* UI-Vision official repo `#1` is `UI-TARS-72B` (`25.5%`); compared here against 2026 `UI-Venus-1.5-30B` (`~54.7%`). Overall averages the 5 benchmarks using OSWorld-G Refined.

Across `11,926` non-refusal benchmark clicks on `gemini-decision-2`, native confidence routes **80%** directly at **87.3% accuracy** (`93%–97%` across mobile, multi-OS, and 4K desktop) and flags the remaining **20%** (`47.9%` unassisted accuracy) for VLM escalation.

---

## Benchmarks, Testing & Offline Audit

Verify every published number offline from the bundled JSON traces (zero API key or external dependencies):

```bash
python3 scripts/audit.py
# Or a single model:
python3 scripts/audit.py --model gemini-decision-2
```

Run tests and linter:

```bash
uv sync --extra dev
uv run ruff check src benchmarks scripts tests
uv run pytest
```

Re-run any benchmark locally (point `GDC_DATA_DIR` or `--data-dir` at your downloaded benchmark root):

```bash
GDC_DATA_DIR=/path/to/gui-benchmarks uv run python benchmarks/run.py \
  --provider gemini --model gemini-decision-2 --dataset screenspot_v2 --out-json outputs/ssv2.json

# Or run all 6 suites:
GDC_DATA_DIR=/path/to/gui-benchmarks uv run python benchmarks/run.py \
  --provider openrouter --model typesafe/jev-1.16 --dataset all --out-dir outputs/jev
```

---

## Repository Structure

```text
grounding-decision-cascade/
├── assets/                 # README figures
├── configs/
│   └── models.json         # Declarative per-model settings (add or tune models without editing code)
├── src/                    # Core grounding library & CLI entrypoint (`grounding_decision_cascade`)
│   ├── __init__.py         # Public API exports
│   ├── cascade.py          # Dynamic 1-call / 2-stage cascade orchestration
│   ├── geometry.py         # Strip math, dynamic aspect-aware tiling & crop boxes, overlays
│   ├── prompts.py          # Percent-strip decision prompt builders
│   ├── backends.py         # Async Google Decisions & OpenRouter Decisions transports
│   ├── config.py           # JSON config loader & model matcher
│   └── cli.py              # `gdc click` CLI entrypoint
├── benchmarks/
│   ├── datasets.py         # Official loaders & exact evaluators for all 5 benchmarks
│   └── run.py              # Async benchmark runner (single suite or all)
├── scripts/
│   └── audit.py            # Zero-dependency offline trace verifier
├── results/
│   └── traces/             # Raw JSON traces (4 models x 6 suites, 52,216 clicks, 0 errors)
└── tests/                  # Unit tests for config, geometry, cascade logic, and trace audit
```

---

## License

Apache-2.0. Built at [Duzz](https://duzz.ai). Read more in the [blog post](https://duzz.ai/blog/cheap-fast-calibrated-clicking-with-decision-models).

[^1]: Amortized mobile/web latencies combining Stage-1 (`40%–68%` of clicks) and 2-stage passes from warm `c=1` AWS `eu-north-1` probes for OpenRouter models (`467–805 ms` 1-call; `1.0–1.4 s` 2-stage) and idle traces for `gemini-decision-2` (`~0.9 s` 1-call; `~1.9 s` 2-stage). Local preprocessing adds `15–85 ms`.
