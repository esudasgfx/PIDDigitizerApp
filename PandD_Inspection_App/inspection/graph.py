"""Connectivity graph construction and validation for enriched P&ID JSON."""

from __future__ import annotations

import logging
import re
from collections import Counter
from typing import Any

import networkx as nx

from config import settings

logger = logging.getLogger(__name__)

TAG_SUFFIX_RE = re.compile(r"\d+$")


def _iter_original_objects(data: dict[str, Any]) -> list[dict]:
    objects: list[dict] = []
    for key in ("objects", "detections", "equipment", "instruments", "valves", "pumps", "texts"):
        value = data.get(key, [])
        if isinstance(value, list):
            objects.extend(item for item in value if isinstance(item, dict))
    return objects


def _tag_for(item: dict) -> str | None:
    for key in ("tag", "tag_name", "line_number_tag", "name", "id"):
        value = item.get(key)
        if value:
            return str(value)
    if item.get("kind") == "text" or str(item.get("label", "")).lower() == "text":
        text = item.get("text")
        return str(text) if text else None
    return None


def _node_type(item: dict) -> str:
    return str(item.get("kind") or item.get("type") or item.get("label") or "object")


def _edge_records(data: dict[str, Any]) -> list[dict]:
    edges: list[dict] = []
    for key in ("lines", "connections", "edges"):
        value = data.get(key, [])
        if isinstance(value, list):
            for item in value:
                if isinstance(item, dict):
                    edges.append(item)
    return edges


def _edge_endpoints(edge: dict) -> tuple[str | None, str | None]:
    source = edge.get("source_tag") or edge.get("source") or edge.get("from") or edge.get("from_tag")
    target = edge.get("destination_tag") or edge.get("target") or edge.get("to") or edge.get("to_tag")
    return (str(source) if source else None, str(target) if target else None)


def serialize_graph(graph: nx.DiGraph) -> dict:
    """Return a JSON-serializable graph summary."""

    components = list(nx.weakly_connected_components(graph)) if graph.number_of_nodes() else []
    return {
        "nodes": [
            {"id": node, **{key: value for key, value in attrs.items() if _jsonable(value)}}
            for node, attrs in graph.nodes(data=True)
        ],
        "edges": [
            {"source": source, "target": target, **{key: value for key, value in attrs.items() if _jsonable(value)}}
            for source, target, attrs in graph.edges(data=True)
        ],
        "metadata": {
            "total_nodes": graph.number_of_nodes(),
            "total_edges": graph.number_of_edges(),
            "isolated_components": len(components),
            "isolated_nodes": list(nx.isolates(graph)),
        },
    }


def _jsonable(value: Any) -> bool:
    return isinstance(value, (str, int, float, bool, type(None), list, dict))


def build_connectivity_graph(
    initial_data: dict[str, Any] | None,
    validated_objects: list[dict],
    *,
    low_confidence_threshold: float | None = None,
) -> dict:
    """Build and validate a directed connectivity graph.

    Args:
        initial_data: Optional initial extraction JSON from another digitizer.
        validated_objects: Detection/inspection objects with tags/line metadata.
        low_confidence_threshold: Confidence threshold used for summary warnings.
    """

    data = initial_data or {}
    graph = nx.DiGraph()
    all_objects = _iter_original_objects(data) + [obj for obj in validated_objects if isinstance(obj, dict)]

    tags: list[str] = []
    low_confidence_items: list[dict] = []
    for idx, item in enumerate(all_objects):
        tag = _tag_for(item)
        if tag:
            tags.append(tag)
            graph.add_node(
                tag,
                label=tag,
                object_type=_node_type(item),
                confidence=item.get("confidence"),
                source_id=item.get("id") or f"object_{idx}",
            )

        confidence = item.get("confidence")
        threshold = settings.low_confidence_threshold if low_confidence_threshold is None else low_confidence_threshold
        if isinstance(confidence, (float, int)) and confidence < threshold:
            low_confidence_items.append(
                {
                    "id": item.get("id") or tag or f"object_{idx}",
                    "label": item.get("label") or item.get("type") or item.get("text"),
                    "confidence": float(confidence),
                    "threshold": threshold,
                }
            )

    dangling_edges: list[dict] = []
    missing_line_numbers: list[dict] = []
    for idx, edge in enumerate(_edge_records(data)):
        source, target = _edge_endpoints(edge)
        if not edge.get("line_number_tag") and not edge.get("line_number"):
            missing_line_numbers.append({"edge_index": idx, "source": source, "target": target})
        if not source or not target or source not in graph.nodes or target not in graph.nodes:
            dangling_edges.append({"edge_index": idx, "source": source, "target": target})
            continue
        graph.add_edge(
            source,
            target,
            line_number=edge.get("line_number_tag") or edge.get("line_number") or "",
            label=edge.get("label") or edge.get("line_number_tag") or "",
            confidence=edge.get("confidence"),
        )

    tag_counts = Counter(tags)
    duplicates = sorted(tag for tag, count in tag_counts.items() if count > 1)
    missing_suffixes = sorted(tag for tag in set(tags) if not TAG_SUFFIX_RE.search(tag))

    serialized = serialize_graph(graph)
    validation_summary = {
        "total_unique_tags": len(set(tags)),
        "duplicates": duplicates,
        "low_confidence_items": low_confidence_items,
        "missing_suffixes": missing_suffixes,
        "dangling_edges": dangling_edges,
        "missing_line_numbers": missing_line_numbers,
    }
    serialized["validation_summary"] = validation_summary
    return serialized
