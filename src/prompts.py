"""Prompt builders for the percent-strip decision cascade."""

from __future__ import annotations

from typing import Any

from PIL import Image

from .backends import ImageBlock, StateBlock, TextBlock
from .geometry import draw_tiled_grid, part_bounds, part_desc, strip_options

S1_DIRECT_CHECK_QUESTION: dict[str, Any] = {
    "type": "choice",
    "instructions": (
        "Decide whether the target element is large and unmistakable enough to click accurately "
        "from this full-screen view alone, or whether a zoomed-in crop is needed."
    ),
    "criteria": {
        "direct": (
            "The target element is large, unmistakable, and clearly localized on the full screen; "
            "a direct click will hit it without zooming in."
        ),
        "zoom": (
            "The target element is small, crowded, subtle, or ambiguous on the full screen; "
            "a closer zoomed-in crop is needed to pinpoint it reliably."
        ),
    },
}

_EXISTS_S1_QUESTION: dict[str, Any] = {
    "type": "choice",
    "instructions": (
        "Check the full screen carefully: is the exact UI element requested by the instruction "
        "actually visible anywhere on this screen, or is it absent / impossible to fulfill here?"
    ),
    "criteria": {
        "present": "The exact requested UI element IS currently visible somewhere on this screen.",
        "absent": "The requested UI element is NOT visible anywhere on this screen.",
    },
}


def _coord_explainer(target_phrase: str) -> str:
    return (
        f"Each answer option names a region of {target_phrase} by position, in percent of the image "
        "width (x, from the left edge) and height (y, from the top edge). Strip options give only an "
        "x range (vertical strips, full height) or only a y range (horizontal strips, full width)."
    )


def format_intent(instruction: str, w: int, h: int, *, allow_refusal: bool = False) -> str:
    clean = instruction.strip()
    noun = "this mobile app" if (w / float(max(1, h)) < 0.90) else "this desktop software"
    if allow_refusal:
        lead = f"Target query: {clean}" if clean.endswith("?") else f"It wants to: {clean}."
        return (
            f"A test agent is using {noun}. {lead} "
            "If the exact target UI element is visible on this screen, it will click that element next; "
            "if no matching element exists on this screen, it will refuse."
        )
    if clean.endswith("?"):
        return f"A test agent is using {noun}. Target query: {clean} It will click that exact UI element next."
    return f"A test agent is using {noun}. It wants to: {clean}. It will click exactly one UI element next."


def build_s1_global(
    rgb: Image.Image,
    instruction: str,
    *,
    n_strips: int = 64,
    allow_refusal: bool = False,
    enable_s1_direct_check: bool = False,
    extra_prefix: str = "",
) -> tuple[list[StateBlock], dict[str, dict[str, Any]]]:
    w, h = rgb.size
    col_crit, _ = strip_options("col", n_strips)
    row_crit, _ = strip_options("row", n_strips)
    state = (
        extra_prefix
        + f"{format_intent(instruction, w, h, allow_refusal=allow_refusal)} "
        + _coord_explainer("the screenshot")
    )
    blocks: list[StateBlock] = [TextBlock(state), ImageBlock(rgb, resolution="ultra_high", quality=82)]
    questions: dict[str, dict[str, Any]] = {
        "col": {
            "type": "choice",
            "instructions": "Which vertical strip contains the center of the UI element the agent should click next?",
            "criteria": col_crit,
        },
        "row": {
            "type": "choice",
            "instructions": "Which horizontal strip contains the center of the UI element the agent should click next?",
            "criteria": row_crit,
        },
    }
    if enable_s1_direct_check:
        questions["s1_zoom"] = S1_DIRECT_CHECK_QUESTION
    if allow_refusal:
        questions["exists_s1"] = _EXISTS_S1_QUESTION
    return blocks, questions


def build_s1_tiled(
    rgb: Image.Image,
    instruction: str,
    *,
    cols: int,
    rows: int,
    allow_refusal: bool = False,
    enable_s1_direct_check: bool = False,
    extra_prefix: str = "",
) -> tuple[list[StateBlock], dict[str, dict[str, Any]], dict[str, tuple[int, int, int, int]]]:
    w, h = rgb.size
    grid_img = draw_tiled_grid(rgb, rows=rows, cols=cols)
    col_crit, _ = strip_options("col", 16)
    row_crit, _ = strip_options("row", 16)
    n_parts = rows * cols
    tag_list = ", ".join(f"<{r},{c}>" for r in range(rows) for c in range(cols))
    state = (
        extra_prefix
        + f"{format_intent(instruction, w, h, allow_refusal=allow_refusal)} "
        f"You are given {n_parts + 1} images of the same screenshot: first, the full screen divided by a "
        f"{rows}x{cols} cyan grid into {n_parts} labeled parts ({tag_list}); "
        f"followed by zoomed-in native crops of each individual part ({tag_list}). "
        "Each strip option names a position inside a part's image, in percent of that part's width "
        "(x, from its left edge) or height (y, from its top edge)."
    )
    blocks: list[StateBlock] = [
        TextBlock(state),
        TextBlock(f"Full screen with {rows}x{cols} grid ({tag_list}):"),
        ImageBlock(grid_img, resolution="high", quality=80),
    ]
    bounds_by_key: dict[str, tuple[int, int, int, int]] = {}
    part_criteria: dict[str, str] = {}
    questions: dict[str, dict[str, Any]] = {}
    for r in range(rows):
        for c in range(cols):
            b = part_bounds(r, c, rows, cols, w, h, overlap_frac=0.06)
            tag = f"<{r},{c}>"
            pkey = f"p{r}_{c}"
            desc = part_desc(r, c, rows, cols)
            bounds_by_key[pkey] = b
            part_criteria[pkey] = (
                f"Part {tag} ({desc}) contains the center of the exact UI element the agent should click next."
            )
            blocks.append(TextBlock(f"Part {tag} ({desc}):"))
            blocks.append(ImageBlock(rgb.crop(b), resolution="high", quality=82))
            questions[f"col_{r}_{c}"] = {
                "type": "choice",
                "instructions": f"Looking ONLY inside Part {tag} ({desc}), which vertical strip contains the center of the UI element the agent should click next?",
                "criteria": col_crit,
            }
            questions[f"row_{r}_{c}"] = {
                "type": "choice",
                "instructions": f"Looking ONLY inside Part {tag} ({desc}), which horizontal strip contains the center of the UI element the agent should click next?",
                "criteria": row_crit,
            }
    questions["part"] = {
        "type": "choice",
        "instructions": f"Which of the {n_parts} parts ({tag_list}) contains the center of the exact UI element the agent should click next?",
        "criteria": part_criteria,
    }
    if enable_s1_direct_check:
        questions["s1_zoom"] = S1_DIRECT_CHECK_QUESTION
    if allow_refusal:
        questions["exists_s1"] = _EXISTS_S1_QUESTION
    return blocks, questions, bounds_by_key


def build_s2_with_overview(
    rgb: Image.Image,
    overview: Image.Image,
    crop_img: Image.Image,
    instruction: str,
    *,
    n_strips: int = 64,
    allow_refusal: bool = False,
) -> tuple[list[StateBlock], dict[str, dict[str, Any]]]:
    w, h = rgb.size
    col_crit, _ = strip_options("col", n_strips)
    row_crit, _ = strip_options("row", n_strips)
    state = (
        f"{format_intent(instruction, w, h, allow_refusal=allow_refusal)} "
        "You are given two images: first, the full screen with a cyan rectangle marking the zoomed region "
        "for context; second, the zoomed-in native crop of that region. "
        "Each coordinate option names a position inside the SECOND image (the zoomed crop ONLY), "
        "in percent of the zoomed crop's width (x, from its left edge) or height (y, from its top edge)."
    )
    blocks: list[StateBlock] = [
        TextBlock(state),
        TextBlock("Full screen context (cyan rectangle shows zoomed region):"),
        ImageBlock(overview, resolution="medium", max_side=1280, quality=90),
        TextBlock("Zoomed region (answer coordinates inside THIS image ONLY):"),
        ImageBlock(crop_img, resolution="ultra_high", max_side=2048, quality=90),
    ]
    questions: dict[str, dict[str, Any]] = {
        "col": {
            "type": "choice",
            "instructions": "Looking ONLY inside the zoomed region (Image 2), which vertical strip contains the center of the UI element the agent should click next?",
            "criteria": col_crit,
        },
        "row": {
            "type": "choice",
            "instructions": "Looking ONLY inside the zoomed region (Image 2), which horizontal strip contains the center of the UI element the agent should click next?",
            "criteria": row_crit,
        },
        "present": {
            "type": "choice",
            "instructions": (
                "Look closely at the zoomed region (Image 2) and compare against the full screen (Image 1). "
                "Is the exact target UI element actually visible inside Image 2, or is it outside the cyan rectangle elsewhere on the screen?"
            ),
            "criteria": {
                "inside": "The exact target UI element IS clearly visible inside the zoomed region (Image 2).",
                "outside": "The exact target UI element is NOT visible inside Image 2; it is located outside the cyan box elsewhere on Image 1.",
            },
        },
        "outside_dir": {
            "type": "choice",
            "instructions": "If the target is NOT inside the cyan box in Image 1, where relative to the cyan box is it located?",
            "criteria": {
                "inside": "It is inside the cyan box.",
                "left": "Immediately to the LEFT of the cyan box.",
                "right": "Immediately to the RIGHT of the cyan box.",
                "above": "Immediately ABOVE the cyan box.",
                "below": "Immediately BELOW the cyan box.",
                "far": "In a completely different area of the screen far from the cyan box.",
            },
        },
    }
    if allow_refusal:
        questions["exists_s2"] = {
            "type": "choice",
            "instructions": (
                "Looking closely at BOTH the full screen (Image 1) and the high-resolution zoomed region (Image 2): "
                "does the exact requested UI element actually exist on this screen, or is it absent from the screen?"
            ),
            "criteria": {
                "present": "The exact requested UI element DOES exist on this screen.",
                "absent": "The requested UI element does NOT exist anywhere on this screen.",
            },
        }
    return blocks, questions


def build_s2_single_crop(
    rgb: Image.Image,
    crop_img: Image.Image,
    instruction: str,
    *,
    n_strips: int = 64,
    allow_refusal: bool = False,
) -> tuple[list[StateBlock], dict[str, dict[str, Any]]]:
    w, h = rgb.size
    col_crit, _ = strip_options("col", n_strips)
    row_crit, _ = strip_options("row", n_strips)
    state = (
        f"{format_intent(instruction, w, h, allow_refusal=allow_refusal)} "
        "You are looking at a zoomed-in crop of the screenshot. "
        + _coord_explainer("this image")
    )
    blocks: list[StateBlock] = [
        TextBlock(state),
        ImageBlock(crop_img, resolution="ultra_high", max_side=2048, quality=90),
    ]
    questions: dict[str, dict[str, Any]] = {
        "col": {
            "type": "choice",
            "instructions": "Which vertical strip contains the center of the UI element the agent should click next?",
            "criteria": col_crit,
        },
        "row": {
            "type": "choice",
            "instructions": "Which horizontal strip contains the center of the UI element the agent should click next?",
            "criteria": row_crit,
        },
        "present": {
            "type": "choice",
            "instructions": "Is the exact target UI element actually visible inside this zoomed crop?",
            "criteria": {
                "inside": "The exact target UI element IS clearly visible in this image.",
                "outside": "The exact target UI element is NOT visible in this image.",
            },
        },
    }
    if allow_refusal:
        questions["exists_s2"] = {
            "type": "choice",
            "instructions": "Does the exact requested UI element exist inside this view, or is it absent?",
            "criteria": {
                "present": "The exact requested UI element DOES exist here.",
                "absent": "The requested UI element is NOT present here.",
            },
        }
    return blocks, questions


def build_peak_select(
    overview: Image.Image,
    crops: list[Image.Image],
    letters: list[str],
    instruction: str,
) -> tuple[list[StateBlock], dict[str, dict[str, Any]]]:
    state = (
        f"Image 1 is the full UI screenshot showing {len(letters)} candidate regions labeled "
        + ", ".join(letters)
        + ". The following images show zoomed-in crops of each region. "
        f"The user wants to click this exact UI control: {instruction}"
    )
    blocks: list[StateBlock] = [TextBlock(state), ImageBlock(overview, resolution="high", max_side=1280)]
    for im in crops:
        blocks.append(ImageBlock(im, resolution="high", max_side=960))
    criteria = {
        let: f"Region {let} (image {i + 2}) clearly contains the exact target UI element."
        for i, let in enumerate(letters)
    }
    questions = {
        "pick": {
            "type": "choice",
            "instructions": "Inspect the full layout in Image 1 and each zoomed-in region ("
            + ", ".join(letters)
            + "). Which region contains the exact target UI element?",
            "criteria": criteria,
        }
    }
    return blocks, questions
