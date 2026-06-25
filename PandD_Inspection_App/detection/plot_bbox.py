"""Plotly utilities for drawing P&ID detection bounding boxes."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Iterable

from PIL import Image
import plotly.graph_objects as go

logger = logging.getLogger(__name__)


def _confidence_color(confidence: float | None) -> str:
    if confidence is None:
        return "#1f77b4"
    if confidence >= 0.85:
        return "#2ca02c"
    if confidence >= 0.70:
        return "#ffbf00"
    return "#d62728"


def _to_pixels(box_2d: Iterable[float], width: int, height: int, normalized: bool = True) -> tuple[float, float, float, float]:
    y1, x1, y2, x2 = [float(v) for v in box_2d]
    if normalized:
        x1 = x1 / 1000.0 * width
        x2 = x2 / 1000.0 * width
        y1 = y1 / 1000.0 * height
        y2 = y2 / 1000.0 * height
    return x1, y1, x2, y2


def plot_bounding_boxes_go(
    image_path: str | Path,
    boxes: list[dict],
    *,
    normalized: bool = True,
    title: str = "P&ID Detection Overlay",
) -> go.Figure:
    """Overlay colored bounding boxes on an image using Plotly.

    Args:
        image_path: Path to the source image.
        boxes: Dictionaries containing at least ``label`` and ``box_2d``. Optional
            keys: ``confidence`` and ``color``.
        normalized: Whether ``box_2d`` uses Gemini's 0-1000 coordinate system.
        title: Figure title.
    """

    image = Image.open(image_path).convert("RGB")
    width, height = image.size

    fig = go.Figure()
    fig.add_layout_image(
        dict(
            source=image,
            xref="x",
            yref="y",
            x=0,
            y=0,
            sizex=width,
            sizey=height,
            sizing="stretch",
            layer="below",
        )
    )

    for box in boxes:
        if "box_2d" not in box:
            logger.debug("Skipping box without box_2d: %s", box)
            continue
        confidence = box.get("confidence")
        color = box.get("color") or _confidence_color(confidence)
        x1, y1, x2, y2 = _to_pixels(box["box_2d"], width, height, normalized=normalized)
        label = str(box.get("label", "object"))
        if confidence is not None:
            label = f"{label} ({float(confidence):.2f})"

        fig.add_shape(
            type="rect",
            x0=x1,
            y0=y1,
            x1=x2,
            y1=y2,
            line=dict(color=color, width=2),
            fillcolor="rgba(0,0,0,0)",
        )
        fig.add_annotation(
            x=x1,
            y=max(y1 - 8, 0),
            text=label,
            showarrow=False,
            font=dict(color=color, size=11),
            bgcolor="rgba(255,255,255,0.75)",
            bordercolor=color,
            borderwidth=1,
        )

    fig.update_xaxes(range=[0, width], visible=False)
    fig.update_yaxes(range=[height, 0], visible=False, scaleanchor="x")
    fig.update_layout(
        title=title,
        width=min(max(width, 800), 1600),
        height=min(max(height, 600), 1200),
        margin=dict(l=0, r=0, t=40, b=0),
        plot_bgcolor="white",
    )
    return fig


def export_bounding_boxes_png(
    image_path: str | Path,
    boxes: list[dict],
    output_path: str | Path,
    *,
    normalized: bool = True,
    scale: int = 2,
) -> Path:
    """Export the Plotly overlay as a static PNG.

    Plotly static export requires ``kaleido``. The requirement is included in
    this app's requirements file.
    """

    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig = plot_bounding_boxes_go(image_path, boxes, normalized=normalized)
    fig.write_image(str(output), scale=scale)
    return output
