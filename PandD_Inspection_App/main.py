"""CLI entry point for the standalone P&ID inspection application."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from PIL import Image

from config import DEFAULT_CLASSES
from detection.gemini_client import detect_symbols, detect_with_classes, detection_to_dicts, label_kind
from detection.plot_bbox import export_bounding_boxes_png
from inspection.graph import build_connectivity_graph
from inspection.misrecognized import inspect_misrecognized
from inspection.unrecognized import inspect_unrecognized_regions

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s - %(message)s")
logger = logging.getLogger("pandd_inspection")


def _load_json(path: str | Path | None) -> dict[str, Any]:
    if not path:
        return {}
    with open(path, "r", encoding="utf-8") as file:
        return json.load(file)


def _extract_objects(data: dict[str, Any]) -> list[dict]:
    for key in ("objects", "detections"):
        value = data.get(key)
        if isinstance(value, list):
            return [dict(item) for item in value if isinstance(item, dict)]

    objects: list[dict] = []
    for key in ("equipment", "instruments", "valves", "pumps", "texts", "lines"):
        value = data.get(key, [])
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    copied = dict(item)
                    copied.setdefault("kind", key[:-1] if key.endswith("s") else key)
                    objects.append(copied)
    return objects


def _normalize_detection_objects(objects: list[dict]) -> list[dict]:
    normalized: list[dict] = []
    for idx, obj in enumerate(objects):
        copied = dict(obj)
        copied.setdefault("id", f"object_{idx}")
        if "label" not in copied:
            copied["label"] = copied.get("type") or copied.get("kind") or copied.get("text") or "object"
        copied.setdefault("kind", label_kind(str(copied.get("label", copied.get("type", "")))))
        if "confidence" not in copied:
            copied["confidence"] = None
        normalized.append(copied)
    return normalized


def run_pipeline(
    image_path: str | Path,
    *,
    input_json: str | Path | None = None,
    class_list: list[str] | None = None,
    run_gemini_inspection: bool = True,
) -> dict[str, Any]:
    """Run detection, inspection, and graph validation."""

    image_path = Path(image_path)
    initial_data = _load_json(input_json)
    objects = _extract_objects(initial_data)

    if objects:
        logger.info("Using %s objects from input JSON", len(objects))
    else:
        classes = class_list or DEFAULT_CLASSES
        try:
            logger.info("Running class-based Gemini detection for %s classes", len(classes))
            detected = detect_with_classes(image_path, classes)
        except Exception as exc:
            logger.warning("Class-based detection failed (%s); falling back to natural-language detection", exc)
            detected = detect_symbols(
                "Detect all P&ID symbols, including valves, instruments, pumps, vessels, text, lines, and arrows.",
                image_path,
            )
        objects = detection_to_dicts(detected)

    objects = _normalize_detection_objects(objects)
    image = Image.open(image_path).convert("RGB")

    logger.info("Running unrecognized object inspection")
    unrecognized_regions = inspect_unrecognized_regions(image, objects)

    logger.info("Running misrecognized object inspection")
    misrecognized = inspect_misrecognized(image, objects, run_gemini_checks=run_gemini_inspection)

    logger.info("Building connectivity graph")
    connectivity_graph = build_connectivity_graph(initial_data, objects)

    enriched = {
        "source_image": str(image_path),
        "objects": objects,
        "unrecognized_regions": unrecognized_regions,
        "misrecognized": misrecognized,
        "connectivity_graph": connectivity_graph,
        "validation_summary": connectivity_graph.get("validation_summary", {}),
        "metadata": {
            "object_count": len(objects),
            "unrecognized_count": len(unrecognized_regions),
            "misrecognized_count": len(misrecognized),
            "bbox_coordinate_system": "Gemini normalized [y1,x1,y2,x2] 0-1000 unless bbox_units is pixels",
        },
    }
    return enriched


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="P&ID digitization inspection pipeline.")
    parser.add_argument("--image", required=True, help="Path to the P&ID image.")
    parser.add_argument("--input_json", help="Optional initial digitization JSON.")
    parser.add_argument("--output", default="enriched_output.json", help="Output enriched JSON path.")
    parser.add_argument(
        "--classes",
        nargs="*",
        default=None,
        help="Optional class list for Gemini detection. Defaults to config.DEFAULT_CLASSES.",
    )
    parser.add_argument(
        "--visualization",
        help="Optional PNG path for confidence-colored bounding-box overlay.",
    )
    parser.add_argument(
        "--skip-gemini-inspection",
        action="store_true",
        help="Skip Gemini symbol/text verification and run geometry/text-position checks only.",
    )
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    enriched = run_pipeline(
        args.image,
        input_json=args.input_json,
        class_list=args.classes,
        run_gemini_inspection=not args.skip_gemini_inspection,
    )

    with open(output_path, "w", encoding="utf-8") as file:
        json.dump(enriched, file, indent=2)
    logger.info("Enriched JSON written to %s", output_path)

    if args.visualization:
        export_bounding_boxes_png(args.image, enriched["objects"], args.visualization)
        logger.info("Visualization written to %s", args.visualization)


if __name__ == "__main__":
    main()
