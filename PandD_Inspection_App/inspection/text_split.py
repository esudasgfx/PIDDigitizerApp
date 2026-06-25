"""Distance-based split text detection from Kim et al. 2025, Eq. (4)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

from config import settings


@dataclass(frozen=True)
class TextBox:
    id: str
    text: str
    box_2d: tuple[float, float, float, float]

    @property
    def y1(self) -> float:
        return self.box_2d[0]

    @property
    def x1(self) -> float:
        return self.box_2d[1]

    @property
    def y2(self) -> float:
        return self.box_2d[2]

    @property
    def x2(self) -> float:
        return self.box_2d[3]

    @property
    def width(self) -> float:
        return self.x2 - self.x1

    @property
    def height(self) -> float:
        return self.y2 - self.y1

    @property
    def cx(self) -> float:
        return (self.x1 + self.x2) / 2.0

    @property
    def cy(self) -> float:
        return (self.y1 + self.y2) / 2.0


def _as_text_box(item: dict, idx: int) -> TextBox:
    raw_box = item.get("box_2d") or item.get("bbox")
    if raw_box is None:
        raise ValueError(f"text box {idx} is missing box_2d/bbox")
    return TextBox(
        id=str(item.get("id") or item.get("tag") or f"text_{idx}"),
        text=str(item.get("text") or item.get("label") or ""),
        box_2d=tuple(float(v) for v in raw_box),
    )


def _horizontal_gap(query: TextBox, target: TextBox) -> float:
    """Eq. (4): dx = min(|xmax,q - xmin,t|, |xmax,t - xmin,q|)."""

    return min(abs(query.x2 - target.x1), abs(target.x2 - query.x1))


def _vertical_gap(query: TextBox, target: TextBox) -> float:
    return min(abs(query.y2 - target.y1), abs(target.y2 - query.y1))


def _axis_for(query: TextBox, text_height_low: int, text_height_high: int) -> str:
    if text_height_low <= query.height <= text_height_high:
        return "x"
    if text_height_low <= query.width <= text_height_high:
        return "y"
    return "diagonal"


def _is_aligned(query: TextBox, target: TextBox, axis: str, threshold: float) -> bool:
    if axis == "x":
        return abs(query.cy - target.cy) <= max(threshold, min(query.height, target.height))
    if axis == "y":
        return abs(query.cx - target.cx) <= max(threshold, min(query.width, target.width))

    dx = abs(query.cx - target.cx)
    dy = abs(query.cy - target.cy)
    if dx == 0 and dy == 0:
        return True
    if dx == 0 or dy == 0:
        return False
    slope = dy / dx
    return 0.35 <= slope <= 2.85


def _merge_boxes(boxes: Iterable[TextBox]) -> list[float]:
    boxes = list(boxes)
    return [
        min(box.y1 for box in boxes),
        min(box.x1 for box in boxes),
        max(box.y2 for box in boxes),
        max(box.x2 for box in boxes),
    ]


def detect_split_texts(
    text_boxes: list[dict],
    *,
    distance_threshold: float | None = None,
    text_height_low: int | None = None,
    text_height_high: int | None = None,
) -> list[dict]:
    """Detect text boxes that likely belong to one split string.

    The implementation follows the paper's distance-based method: compute the
    minimum box-to-box horizontal/vertical distance, filter by likely text
    orientation, and flag boxes with at least one aligned neighbor within Dt.
    """

    dt = settings.distance_threshold if distance_threshold is None else distance_threshold
    low = settings.text_height_low if text_height_low is None else text_height_low
    high = settings.text_height_high if text_height_high is None else text_height_high

    parsed = [_as_text_box(item, idx) for idx, item in enumerate(text_boxes)]
    flags: list[dict] = []
    seen_pairs: set[tuple[str, str]] = set()

    for query in parsed:
        candidates: list[TextBox] = []
        axis = _axis_for(query, low, high)
        for target in parsed:
            if query.id == target.id:
                continue
            horizontal = _horizontal_gap(query, target)
            vertical = _vertical_gap(query, target)
            near = horizontal <= dt or vertical <= dt
            if near and _is_aligned(query, target, axis, dt):
                candidates.append(target)

        for target in candidates:
            pair = tuple(sorted((query.id, target.id)))
            if pair in seen_pairs:
                continue
            seen_pairs.add(pair)
            merged = _merge_boxes([query, target])
            flags.append(
                {
                    "type": "split_text_position_error",
                    "ids": list(pair),
                    "texts": [query.text, target.text],
                    "axis": axis,
                    "distance_threshold": dt,
                    "merged_box_2d": merged,
                    "message": "Adjacent aligned text boxes may be fragments of one string.",
                }
            )

    return flags
