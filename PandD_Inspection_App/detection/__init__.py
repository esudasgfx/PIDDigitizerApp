"""Gemini-backed detection and Plotly visualization utilities."""

from .gemini_client import (
    BBoxList,
    BoundingBox,
    PatchClassification,
    TextCorrection,
    SymbolVerification,
    classify_patch,
    convert_image2bs64,
    correct_text,
    detect_symbols,
    detect_with_classes,
    verify_symbol,
)
from .plot_bbox import export_bounding_boxes_png, plot_bounding_boxes_go

__all__ = [
    "BBoxList",
    "BoundingBox",
    "PatchClassification",
    "TextCorrection",
    "SymbolVerification",
    "classify_patch",
    "convert_image2bs64",
    "correct_text",
    "detect_symbols",
    "detect_with_classes",
    "export_bounding_boxes_png",
    "plot_bounding_boxes_go",
    "verify_symbol",
]
