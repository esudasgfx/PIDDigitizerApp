"""Configuration for the standalone P&ID inspection application."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Tuple

from dotenv import load_dotenv

load_dotenv()


def _get_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return float(value)


def _get_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None or value == "":
        return default
    return int(value)


@dataclass(frozen=True)
class InspectionConfig:
    """Thresholds from Kim et al. 2025, Table 6.

    The paper reports inspection patch size as 300 x 200 px with stride at half
    the patch dimensions: 150 px horizontally and 100 px vertically.
    """

    gemini_api_key: str | None = os.getenv("GEMINI_API_KEY")
    gemini_model: str = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

    inspection_patch_size: Tuple[int, int] = (
        _get_int("INSPECTION_PATCH_WIDTH", 300),
        _get_int("INSPECTION_PATCH_HEIGHT", 200),
    )
    stride: Tuple[int, int] = (
        _get_int("INSPECTION_STRIDE_WIDTH", 150),
        _get_int("INSPECTION_STRIDE_HEIGHT", 100),
    )

    symbol_similarity_threshold: float = _get_float("SYMBOL_SIMILARITY_THRESHOLD", 0.80)
    line_similarity_threshold: float = _get_float("LINE_SIMILARITY_THRESHOLD", 0.90)
    arrow_similarity_threshold: float = _get_float("ARROW_SIMILARITY_THRESHOLD", 0.90)
    text_height_low: int = _get_int("TEXT_HEIGHT_LOW", 45)
    text_height_high: int = _get_int("TEXT_HEIGHT_HIGH", 55)
    distance_threshold: int = _get_int("DISTANCE_THRESHOLD", 25)
    line_inside_symbol_threshold: int = _get_int("LINE_INSIDE_SYMBOL_THRESHOLD", 5)
    low_confidence_threshold: float = _get_float("LOW_CONFIDENCE_THRESHOLD", 0.70)
    min_patch_foreground_pixels: int = _get_int("MIN_PATCH_FOREGROUND_PIXELS", 20)


DEFAULT_CLASSES = [
    "valve",
    "pump",
    "instrument",
    "vessel",
    "tank",
    "heat_exchanger",
    "compressor",
    "text",
    "line",
    "arrow",
    "flange",
    "annotation",
]


settings = InspectionConfig()
