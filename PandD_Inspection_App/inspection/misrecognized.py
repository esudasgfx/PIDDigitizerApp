"""Misrecognized object inspection from Kim et al. 2025, Section 5."""

from __future__ import annotations

import logging
import math
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np
from PIL import Image

from config import settings
from detection.gemini_client import (
    SymbolVerification,
    TextCorrection,
    correct_text,
    label_kind,
    verify_symbol,
)
from inspection.text_split import detect_split_texts

logger = logging.getLogger(__name__)

ANNOTATION_LABELS = ("annotation", "note", "cloud", "callout", "comment")
COMPOSITE_SYMBOL_HINTS = ("heat_exchanger", "filter", "strainer", "composite")


def _box_to_pixels(box_2d: Iterable[float], width: int, height: int, *, normalized: bool = True) -> tuple[float, float, float, float]:
    y1, x1, y2, x2 = [float(v) for v in box_2d]
    if normalized:
        y1 = y1 / 1000.0 * height
        y2 = y2 / 1000.0 * height
        x1 = x1 / 1000.0 * width
        x2 = x2 / 1000.0 * width
    return x1, y1, x2, y2


def _box_to_yxyx(box_xyxy: tuple[float, float, float, float]) -> list[float]:
    x1, y1, x2, y2 = box_xyxy
    return [y1, x1, y2, x2]


def _crop(image: Image.Image, obj: dict, *, normalized: bool = True) -> Image.Image:
    width, height = image.size
    box = obj.get("box_2d") or obj.get("bbox")
    if box is None:
        raise ValueError(f"object {obj.get('id', obj.get('label'))} is missing box_2d/bbox")
    x1, y1, x2, y2 = _box_to_pixels(box, width, height, normalized=normalized)
    return image.crop((max(0, x1), max(0, y1), min(width, x2), min(height, y2)))


def _object_id(obj: dict, prefix: str, idx: int) -> str:
    return str(obj.get("id") or obj.get("tag") or obj.get("line_number_tag") or f"{prefix}_{idx}")


def _is_symbol(obj: dict) -> bool:
    kind = obj.get("kind") or obj.get("type") or label_kind(str(obj.get("label", "")))
    return str(kind).lower() == "symbol"


def _is_text(obj: dict) -> bool:
    kind = obj.get("kind") or obj.get("type") or label_kind(str(obj.get("label", "")))
    return str(kind).lower() == "text"


def _is_line(obj: dict) -> bool:
    kind = obj.get("kind") or obj.get("type") or label_kind(str(obj.get("label", "")))
    return str(kind).lower() == "line"


def _is_annotation(obj: dict) -> bool:
    label = str(obj.get("label") or obj.get("type") or "").lower()
    kind = str(obj.get("kind") or "").lower()
    return kind == "annotation" or any(token in label for token in ANNOTATION_LABELS)


def _is_composite_symbol(obj: dict) -> bool:
    label = str(obj.get("label") or obj.get("type") or "").lower()
    return bool(obj.get("composite")) or any(token in label for token in COMPOSITE_SYMBOL_HINTS)


def inspect_symbols(
    image: Image.Image | str | Path,
    symbols: list[dict],
    *,
    normalized: bool = True,
    verifier: Callable[[Image.Image], SymbolVerification] | None = None,
    threshold: float | None = None,
) -> list[dict]:
    """Verify symbol classes and confidence with Gemini."""

    pil_image = Image.open(image).convert("RGB") if isinstance(image, (str, Path)) else image.convert("RGB")
    min_conf = settings.symbol_similarity_threshold if threshold is None else threshold
    verifier = verifier or (lambda crop: verify_symbol(crop, [str(s.get("label", "")) for s in symbols]))
    flags: list[dict] = []

    for idx, symbol in enumerate(symbols):
        expected_label = str(symbol.get("label") or symbol.get("type") or "")
        try:
            result = verifier(_crop(pil_image, symbol, normalized=normalized))
        except Exception as exc:
            logger.warning("Symbol verification failed for %s: %s", expected_label, exc)
            continue
        expected_norm = expected_label.strip().lower()
        correct_norm = result.correct_label.strip().lower()
        if correct_norm != expected_norm or result.confidence < min_conf:
            flags.append(
                {
                    "id": _object_id(symbol, "symbol", idx),
                    "type": "symbol_misrecognition",
                    "original_label": expected_label,
                    "suggested_label": result.correct_label,
                    "confidence": result.confidence,
                    "threshold": min_conf,
                    "box_2d": symbol.get("box_2d") or symbol.get("bbox"),
                    "rationale": result.rationale,
                }
            )

    return flags


def estimate_text_rotation_angle(crop: Image.Image) -> float:
    """Estimate text angle using Canny edges and Hough lines."""

    gray = np.array(crop.convert("L"))
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    edges = cv2.Canny(blurred, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=20, minLineLength=10, maxLineGap=5)
    if lines is None:
        return 0.0

    angles: list[float] = []
    for line in lines[:, 0]:
        x1, y1, x2, y2 = line
        angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
        if -45 <= angle <= 45:
            angles.append(angle)
    if not angles:
        return 0.0
    return float(np.median(angles))


def _rotate_to_horizontal(crop: Image.Image, angle: float) -> Image.Image:
    if abs(angle) < 1.0:
        return crop
    return crop.rotate(-angle, expand=True, fillcolor="white")


def _preprocess_text_crop(crop: Image.Image) -> Image.Image:
    gray = np.array(crop.convert("L"))
    blurred = cv2.GaussianBlur(gray, (3, 3), 0)
    _, binary = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return Image.fromarray(binary).convert("RGB")


def inspect_texts(
    image: Image.Image | str | Path,
    text_boxes: list[dict],
    *,
    normalized: bool = True,
    corrector: Callable[[Image.Image, str | None], TextCorrection] = correct_text,
) -> list[dict]:
    """Inspect text OCR/classification and position split errors."""

    pil_image = Image.open(image).convert("RGB") if isinstance(image, (str, Path)) else image.convert("RGB")
    flags: list[dict] = []
    split_boxes: list[dict] = []

    for idx, text_obj in enumerate(text_boxes):
        original_text = str(text_obj.get("text") or text_obj.get("label") or "")
        try:
            crop = _crop(pil_image, text_obj, normalized=normalized)
            angle = estimate_text_rotation_angle(crop)
            prepared = _preprocess_text_crop(_rotate_to_horizontal(crop, angle))
            result = corrector(prepared, original_text)
        except Exception as exc:
            logger.warning("Text correction failed for %s: %s", original_text, exc)
            result = None

        if result is not None and result.corrected_text.strip() != original_text.strip():
            flags.append(
                {
                    "id": _object_id(text_obj, "text", idx),
                    "type": "text_misrecognition",
                    "original_text": original_text,
                    "corrected_text": result.corrected_text,
                    "confidence": result.confidence,
                    "box_2d": text_obj.get("box_2d") or text_obj.get("bbox"),
                    "rationale": result.rationale,
                }
            )

        box = text_obj.get("box_2d") or text_obj.get("bbox")
        if box is not None:
            if normalized:
                width, height = pil_image.size
                x1, y1, x2, y2 = _box_to_pixels(box, width, height, normalized=True)
                box = _box_to_yxyx((x1, y1, x2, y2))
            split_boxes.append(
                {
                    "id": _object_id(text_obj, "text", idx),
                    "text": original_text,
                    "box_2d": box,
                }
            )

    flags.extend(detect_split_texts(split_boxes))
    return flags


def _line_points(line: dict, width: int, height: int, *, normalized: bool = True) -> list[tuple[float, float]]:
    raw_points = line.get("points") or line.get("polyline")
    if raw_points:
        points: list[tuple[float, float]] = []
        for point in raw_points:
            x, y = float(point[0]), float(point[1])
            if normalized:
                x = x / 1000.0 * width
                y = y / 1000.0 * height
            points.append((x, y))
        return points
    box = line.get("box_2d") or line.get("bbox")
    if box is None:
        return []
    x1, y1, x2, y2 = _box_to_pixels(box, width, height, normalized=normalized)
    return [(x1, (y1 + y2) / 2.0), (x2, (y1 + y2) / 2.0)]


def _cross(a: tuple[float, float], b: tuple[float, float], c: tuple[float, float]) -> float:
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


def _segment_intersection(
    p1: tuple[float, float],
    p2: tuple[float, float],
    p3: tuple[float, float],
    p4: tuple[float, float],
) -> tuple[float, float] | None:
    x1, y1 = p1
    x2, y2 = p2
    x3, y3 = p3
    x4, y4 = p4
    denom = (x1 - x2) * (y3 - y4) - (y1 - y2) * (x3 - x4)
    if abs(denom) < 1e-9:
        return None
    px = ((x1 * y2 - y1 * x2) * (x3 - x4) - (x1 - x2) * (x3 * y4 - y3 * x4)) / denom
    py = ((x1 * y2 - y1 * x2) * (y3 - y4) - (y1 - y2) * (x3 * y4 - y3 * x4)) / denom
    if (
        min(x1, x2) - 1e-6 <= px <= max(x1, x2) + 1e-6
        and min(y1, y2) - 1e-6 <= py <= max(y1, y2) + 1e-6
        and min(x3, x4) - 1e-6 <= px <= max(x3, x4) + 1e-6
        and min(y3, y4) - 1e-6 <= py <= max(y3, y4) + 1e-6
    ):
        return (px, py)
    return None


def _rect_edges(rect: tuple[float, float, float, float]) -> list[tuple[tuple[float, float], tuple[float, float]]]:
    x1, y1, x2, y2 = rect
    return [
        ((x1, y1), (x2, y1)),
        ((x2, y1), (x2, y2)),
        ((x2, y2), (x1, y2)),
        ((x1, y2), (x1, y1)),
    ]


def _point_inside_rect(point: tuple[float, float], rect: tuple[float, float, float, float]) -> bool:
    x, y = point
    x1, y1, x2, y2 = rect
    return x1 <= x <= x2 and y1 <= y <= y2


def _clip_segment_length(p1: tuple[float, float], p2: tuple[float, float], rect: tuple[float, float, float, float]) -> float:
    """Liang-Barsky clipping length inside an axis-aligned rectangle."""

    x_min, y_min, x_max, y_max = rect
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    p = [-dx, dx, -dy, dy]
    q = [p1[0] - x_min, x_max - p1[0], p1[1] - y_min, y_max - p1[1]]
    u1, u2 = 0.0, 1.0
    for pi, qi in zip(p, q):
        if abs(pi) < 1e-9:
            if qi < 0:
                return 0.0
        else:
            ratio = qi / pi
            if pi < 0:
                u1 = max(u1, ratio)
            else:
                u2 = min(u2, ratio)
    if u1 > u2:
        return 0.0
    clipped_dx = dx * (u2 - u1)
    clipped_dy = dy * (u2 - u1)
    return math.hypot(clipped_dx, clipped_dy)


def _intersections_and_inside_length(
    points: list[tuple[float, float]],
    rect: tuple[float, float, float, float],
) -> tuple[int, float]:
    intersections: set[tuple[int, int]] = set()
    inside_length = 0.0
    for start, end in zip(points, points[1:]):
        inside_length += _clip_segment_length(start, end, rect)
        for edge_start, edge_end in _rect_edges(rect):
            intersection = _segment_intersection(start, end, edge_start, edge_end)
            if intersection is not None:
                intersections.add((round(intersection[0] * 1000), round(intersection[1] * 1000)))
    return len(intersections), inside_length


def _is_oblique(points: list[tuple[float, float]]) -> bool:
    if len(points) < 2:
        return False
    start, end = points[0], points[-1]
    dx = abs(end[0] - start[0])
    dy = abs(end[1] - start[1])
    if dx < 1e-6 or dy < 1e-6:
        return False
    slope = dy / dx
    return 0.15 < slope < 6.5


def _connected_to_annotation(points: list[tuple[float, float]], annotations: list[dict], width: int, height: int, normalized: bool) -> bool:
    if not _is_oblique(points):
        return False
    for annotation in annotations:
        box = annotation.get("box_2d") or annotation.get("bbox")
        if box is None:
            continue
        rect = _box_to_pixels(box, width, height, normalized=normalized)
        intersections, inside_length = _intersections_and_inside_length(points, rect)
        if intersections > 0 or inside_length > 0:
            return True
    return False


def inspect_lines(
    lines: list[dict],
    symbols: list[dict],
    *,
    image_size: tuple[int, int],
    normalized: bool = True,
    line_inside_threshold: float | None = None,
) -> list[dict]:
    """Apply Section 5.3 intersection-case rules for line-symbol confusion."""

    width, height = image_size
    threshold = settings.line_inside_symbol_threshold if line_inside_threshold is None else line_inside_threshold
    annotations = [symbol for symbol in symbols if _is_annotation(symbol)]
    flags: list[dict] = []

    for line_idx, line in enumerate(lines):
        points = _line_points(line, width, height, normalized=normalized)
        if len(points) < 2:
            continue
        if _connected_to_annotation(points, annotations, width, height, normalized):
            continue

        for symbol_idx, symbol in enumerate(symbols):
            if _is_annotation(symbol):
                continue
            box = symbol.get("box_2d") or symbol.get("bbox")
            if box is None:
                continue
            rect = _box_to_pixels(box, width, height, normalized=normalized)
            intersections, inside_length = _intersections_and_inside_length(points, rect)
            all_inside = all(_point_inside_rect(point, rect) for point in points)
            flag = False
            case = ""
            if intersections == 0 and all_inside and not _is_composite_symbol(symbol):
                flag = True
                case = "0_intersections_line_inside_symbol"
            elif intersections == 1 and inside_length > threshold:
                flag = True
                case = "1_intersection_excess_inside_length"
            elif intersections >= 2:
                flag = True
                case = "2_or_more_intersections"

            if flag:
                flags.append(
                    {
                        "id": f"{_object_id(line, 'line', line_idx)}::{_object_id(symbol, 'symbol', symbol_idx)}",
                        "type": "line_symbol_confusion",
                        "line_id": _object_id(line, "line", line_idx),
                        "symbol_id": _object_id(symbol, "symbol", symbol_idx),
                        "symbol_label": symbol.get("label") or symbol.get("type"),
                        "intersection_count": intersections,
                        "inside_length": inside_length,
                        "threshold": threshold,
                        "case": case,
                        "message": "Line and symbol boundary may be misrecognized.",
                    }
                )

    return flags


def inspect_misrecognized(
    image: Image.Image | str | Path,
    objects: list[dict],
    *,
    normalized: bool = True,
    run_gemini_checks: bool = True,
) -> list[dict]:
    """Run symbol, text, and line misrecognition inspections."""

    pil_image = Image.open(image).convert("RGB") if isinstance(image, (str, Path)) else image.convert("RGB")
    symbols = [obj for obj in objects if _is_symbol(obj) or _is_annotation(obj)]
    texts = [obj for obj in objects if _is_text(obj)]
    lines = [obj for obj in objects if _is_line(obj)]

    flags: list[dict] = []
    if run_gemini_checks:
        flags.extend(inspect_symbols(pil_image, [obj for obj in symbols if not _is_annotation(obj)], normalized=normalized))
        flags.extend(inspect_texts(pil_image, texts, normalized=normalized))
    else:
        split_boxes = []
        for idx, text in enumerate(texts):
            box = text.get("box_2d") or text.get("bbox")
            if box is None:
                continue
            if normalized:
                width, height = pil_image.size
                x1, y1, x2, y2 = _box_to_pixels(box, width, height, normalized=True)
                box = _box_to_yxyx((x1, y1, x2, y2))
            split_boxes.append({"id": _object_id(text, "text", idx), "text": text.get("text", ""), "box_2d": box})
        flags.extend(detect_split_texts(split_boxes))

    flags.extend(inspect_lines(lines, symbols, image_size=pil_image.size, normalized=normalized))
    return flags
