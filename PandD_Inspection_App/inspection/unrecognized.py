"""Unrecognized object inspection from Section 4 of Kim et al. 2025."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Callable

import cv2
import numpy as np
from PIL import Image

from config import settings
from detection.gemini_client import PatchClassification, classify_patch

logger = logging.getLogger(__name__)


def _box_to_pixels(box_2d: list[float], width: int, height: int, *, normalized: bool = True) -> tuple[int, int, int, int]:
    y1, x1, y2, x2 = [float(v) for v in box_2d]
    if normalized:
        y1 = y1 / 1000.0 * height
        y2 = y2 / 1000.0 * height
        x1 = x1 / 1000.0 * width
        x2 = x2 / 1000.0 * width
    x1_i = max(0, min(width, int(round(x1))))
    x2_i = max(0, min(width, int(round(x2))))
    y1_i = max(0, min(height, int(round(y1))))
    y2_i = max(0, min(height, int(round(y2))))
    return x1_i, y1_i, x2_i, y2_i


def binarize_and_invert(image: Image.Image) -> np.ndarray:
    """Return foreground-white/background-black binary image."""

    gray = np.array(image.convert("L"))
    _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    inverted = cv2.bitwise_not(binary)
    return inverted


def mask_recognized_objects(
    inverted_binary: np.ndarray,
    recognized_objects: list[dict],
    *,
    normalized: bool = True,
) -> np.ndarray:
    """Mask recognized bounding boxes with black background."""

    masked = inverted_binary.copy()
    height, width = masked.shape[:2]
    for obj in recognized_objects:
        box = obj.get("box_2d") or obj.get("bbox")
        if not box:
            continue
        x1, y1, x2, y2 = _box_to_pixels(box, width, height, normalized=normalized)
        masked[y1:y2, x1:x2] = 0
    return masked


def generate_patches(
    image: np.ndarray,
    *,
    patch_size: tuple[int, int] | None = None,
    stride: tuple[int, int] | None = None,
) -> list[dict]:
    """Generate overlapping patches as dictionaries with pixel coordinates."""

    patch_w, patch_h = patch_size or settings.inspection_patch_size
    stride_w, stride_h = stride or settings.stride
    height, width = image.shape[:2]
    patches: list[dict] = []

    y_positions = list(range(0, max(height - patch_h + 1, 1), stride_h))
    x_positions = list(range(0, max(width - patch_w + 1, 1), stride_w))
    if not y_positions or y_positions[-1] != max(height - patch_h, 0):
        y_positions.append(max(height - patch_h, 0))
    if not x_positions or x_positions[-1] != max(width - patch_w, 0):
        x_positions.append(max(width - patch_w, 0))

    for y in sorted(set(y_positions)):
        for x in sorted(set(x_positions)):
            y2 = min(y + patch_h, height)
            x2 = min(x + patch_w, width)
            patches.append({"box_2d": [y, x, y2, x2], "array": image[y:y2, x:x2]})
    return patches


def inspect_unrecognized_regions(
    image: Image.Image | str | Path,
    recognized_objects: list[dict],
    *,
    normalized: bool = True,
    patch_classifier: Callable[[Image.Image], PatchClassification] = classify_patch,
    min_foreground_pixels: int | None = None,
) -> list[dict]:
    """Inspect masked patches and return potential unrecognized regions.

    Args:
        image: Source P&ID image.
        recognized_objects: Existing recognitions with ``box_2d``/``bbox``.
        normalized: Whether object boxes use Gemini's normalized coordinates.
        patch_classifier: Injectable classifier used for tests/offline operation.
        min_foreground_pixels: Skip patches below this non-background pixel count.
    """

    pil_image = Image.open(image).convert("RGB") if isinstance(image, (str, Path)) else image.convert("RGB")
    inverted = binarize_and_invert(pil_image)
    masked = mask_recognized_objects(inverted, recognized_objects, normalized=normalized)
    min_pixels = settings.min_patch_foreground_pixels if min_foreground_pixels is None else min_foreground_pixels

    flagged: list[dict] = []
    for idx, patch in enumerate(generate_patches(masked)):
        foreground_pixels = int(np.count_nonzero(patch["array"]))
        if foreground_pixels < min_pixels:
            continue
        patch_image = Image.fromarray(patch["array"]).convert("RGB")
        try:
            classification = patch_classifier(patch_image)
        except Exception as exc:
            logger.warning("Patch classification failed for patch %s: %s", idx, exc)
            continue
        if classification.contains_unrecognized:
            flagged.append(
                {
                    "id": f"unrecognized_{idx}",
                    "label": classification.label or "unrecognized",
                    "box_2d": patch["box_2d"],
                    "bbox_units": "pixels",
                    "confidence": classification.confidence,
                    "foreground_pixels": foreground_pixels,
                    "rationale": classification.rationale,
                }
            )

    return flagged
