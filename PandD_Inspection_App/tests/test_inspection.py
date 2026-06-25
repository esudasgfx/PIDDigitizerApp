from __future__ import annotations

import sys
from pathlib import Path

import cv2
import numpy as np

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from inspection.graph import build_connectivity_graph  # noqa: E402
from inspection.misrecognized import inspect_lines  # noqa: E402
from inspection.text_split import detect_split_texts  # noqa: E402


def _dummy_canvas() -> np.ndarray:
    image = np.ones((120, 120, 3), dtype=np.uint8) * 255
    cv2.rectangle(image, (40, 40), (80, 80), (0, 0, 0), 1)
    cv2.line(image, (20, 60), (100, 60), (0, 0, 0), 1)
    return image


def test_line_symbol_confusion_two_intersections_on_dummy_image() -> None:
    image = _dummy_canvas()
    flags = inspect_lines(
        [{"id": "L1", "label": "line", "points": [(20, 60), (100, 60)]}],
        [{"id": "S1", "label": "valve", "box_2d": [40, 40, 80, 80]}],
        image_size=(image.shape[1], image.shape[0]),
        normalized=False,
    )

    assert len(flags) == 1
    assert flags[0]["case"] == "2_or_more_intersections"
    assert flags[0]["intersection_count"] == 2


def test_line_symbol_confusion_one_intersection_threshold() -> None:
    flags = inspect_lines(
        [{"id": "L2", "label": "line", "points": [(20, 60), (70, 60)]}],
        [{"id": "S1", "label": "valve", "box_2d": [40, 40, 80, 80]}],
        image_size=(120, 120),
        normalized=False,
        line_inside_threshold=5,
    )

    assert len(flags) == 1
    assert flags[0]["case"] == "1_intersection_excess_inside_length"
    assert flags[0]["inside_length"] > 5


def test_line_inside_symbol_zero_intersections_is_flagged() -> None:
    flags = inspect_lines(
        [{"id": "L3", "label": "line", "points": [(50, 50), (70, 70)]}],
        [{"id": "S1", "label": "valve", "box_2d": [40, 40, 80, 80]}],
        image_size=(120, 120),
        normalized=False,
    )

    assert len(flags) == 1
    assert flags[0]["case"] == "0_intersections_line_inside_symbol"


def test_composite_symbol_internal_line_is_not_flagged() -> None:
    flags = inspect_lines(
        [{"id": "L4", "label": "line", "points": [(50, 50), (70, 70)]}],
        [{"id": "HX1", "label": "heat_exchanger", "box_2d": [40, 40, 80, 80], "composite": True}],
        image_size=(120, 120),
        normalized=False,
    )

    assert flags == []


def test_oblique_line_connected_to_annotation_is_exception() -> None:
    flags = inspect_lines(
        [{"id": "L5", "label": "line", "points": [(20, 20), (100, 100)]}],
        [
            {"id": "ANN1", "label": "annotation cloud", "box_2d": [40, 40, 80, 80]},
            {"id": "S1", "label": "valve", "box_2d": [40, 40, 80, 80]},
        ],
        image_size=(120, 120),
        normalized=False,
    )

    assert flags == []


def test_detect_split_texts_adjacent_aligned_boxes() -> None:
    flags = detect_split_texts(
        [
            {"id": "T1", "text": "10-", "box_2d": [10, 10, 60, 45]},
            {"id": "T2", "text": "P-1001", "box_2d": [12, 50, 62, 120]},
        ],
        distance_threshold=25,
        text_height_low=45,
        text_height_high=55,
    )

    assert len(flags) == 1
    assert flags[0]["type"] == "split_text_position_error"


def test_connectivity_graph_validation_summary() -> None:
    payload = {
        "equipment": [
            {"tag": "P-101", "type": "pump", "confidence": 0.95},
            {"tag": "P-101", "type": "pump", "confidence": 0.60},
            {"tag": "VALVE", "type": "valve", "confidence": 0.90},
        ],
        "lines": [
            {"source_tag": "P-101", "destination_tag": "VALVE", "line_number_tag": "10-P-1001"},
            {"source_tag": "P-101", "destination_tag": "MISSING"},
        ],
    }
    graph = build_connectivity_graph(payload, [])
    summary = graph["validation_summary"]

    assert summary["duplicates"] == ["P-101"]
    assert "VALVE" in summary["missing_suffixes"]
    assert len(summary["low_confidence_items"]) == 1
    assert len(summary["dangling_edges"]) == 1
    assert len(summary["missing_line_numbers"]) == 1
