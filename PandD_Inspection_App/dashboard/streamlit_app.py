"""Streamlit dashboard for interactive P&ID inspection."""

from __future__ import annotations

import io
import json
import sys
import tempfile
from pathlib import Path

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image

APP_ROOT = Path(__file__).resolve().parents[1]
if str(APP_ROOT) not in sys.path:
    sys.path.insert(0, str(APP_ROOT))

from config import DEFAULT_CLASSES, settings  # noqa: E402
from detection.plot_bbox import plot_bounding_boxes_go  # noqa: E402
from main import run_pipeline  # noqa: E402


st.set_page_config(page_title="P&ID Inspection Dashboard", layout="wide")


def _save_upload(uploaded_file) -> Path:
    suffix = Path(uploaded_file.name).suffix or ".png"
    handle = tempfile.NamedTemporaryFile(delete=False, suffix=suffix)
    handle.write(uploaded_file.getbuffer())
    handle.close()
    return Path(handle.name)


def _plot_graph(graph_payload: dict) -> go.Figure:
    graph = nx.DiGraph()
    for node in graph_payload.get("nodes", []):
        graph.add_node(node["id"], **node)
    for edge in graph_payload.get("edges", []):
        graph.add_edge(edge["source"], edge["target"], **edge)

    fig = go.Figure()
    if not graph.nodes:
        fig.update_layout(title="No topology graph available")
        return fig

    pos = nx.spring_layout(graph, seed=7)
    edge_x: list[float | None] = []
    edge_y: list[float | None] = []
    edge_text: list[str] = []
    for source, target, attrs in graph.edges(data=True):
        x0, y0 = pos[source]
        x1, y1 = pos[target]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])
        edge_text.append(str(attrs.get("line_number") or attrs.get("label") or ""))

    fig.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            line=dict(width=1.5, color="#888"),
            hoverinfo="none",
            mode="lines",
        )
    )

    node_x = [pos[node][0] for node in graph.nodes]
    node_y = [pos[node][1] for node in graph.nodes]
    labels = [str(node) for node in graph.nodes]
    hover = [json.dumps(attrs, indent=2) for _, attrs in graph.nodes(data=True)]
    fig.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=labels,
            textposition="top center",
            hovertext=hover,
            hoverinfo="text",
            marker=dict(size=18, color="#2ca02c", line=dict(width=1, color="#1f1f1f")),
        )
    )
    fig.update_layout(
        title="Connectivity Graph",
        showlegend=False,
        margin=dict(l=10, r=10, t=40, b=10),
        xaxis=dict(showgrid=False, zeroline=False, visible=False),
        yaxis=dict(showgrid=False, zeroline=False, visible=False),
    )
    return fig


def _json_download(label: str, payload: dict, file_name: str) -> None:
    st.download_button(
        label,
        data=json.dumps(payload, indent=2).encode("utf-8"),
        file_name=file_name,
        mime="application/json",
    )


def _csv_bytes(rows: list[dict]) -> bytes:
    if not rows:
        return b""
    return pd.DataFrame(rows).to_csv(index=False).encode("utf-8")


def main() -> None:
    st.title("Professional P&ID Digitization Inspection")
    st.caption("Gemini detection + Kim et al. 2025 two-stage inspection framework")

    with st.sidebar:
        st.header("Inputs")
        uploaded_image = st.file_uploader("Upload P&ID image", type=["png", "jpg", "jpeg", "webp"])
        uploaded_json = st.file_uploader("Optional initial digitization JSON", type=["json"])
        class_text = st.text_area("Detection classes", value="\n".join(DEFAULT_CLASSES), height=180)
        skip_gemini_inspection = st.checkbox(
            "Skip Gemini symbol/text verification",
            value=False,
            help="Keeps geometry and graph checks; useful for offline demos.",
        )

        st.header("Thresholds")
        st.number_input("Patch width", min_value=20, value=settings.inspection_patch_size[0])
        st.number_input("Patch height", min_value=20, value=settings.inspection_patch_size[1])
        st.number_input("Symbol threshold", min_value=0.0, max_value=1.0, value=settings.symbol_similarity_threshold)
        st.number_input("Text split distance", min_value=0, value=settings.distance_threshold)
        run_button = st.button("Run detection and inspection", type="primary")

    if uploaded_image is None:
        st.info("Upload a P&ID image to begin.")
        return

    image_path = _save_upload(uploaded_image)
    input_json_path = None
    if uploaded_json is not None:
        input_json_path = _save_upload(uploaded_json)

    if run_button:
        with st.spinner("Running inspection pipeline..."):
            classes = [line.strip() for line in class_text.splitlines() if line.strip()]
            st.session_state["result"] = run_pipeline(
                image_path,
                input_json=input_json_path,
                class_list=classes,
                run_gemini_inspection=not skip_gemini_inspection,
            )
            st.session_state["image_path"] = str(image_path)

    result = st.session_state.get("result")
    if not result:
        st.image(Image.open(image_path), caption="Uploaded P&ID", use_container_width=True)
        st.info("Click 'Run detection and inspection' to generate results.")
        return

    image_tab, inspection_tab, graph_tab, export_tab = st.tabs(
        ["Image", "Inspection Results", "Topology Graph", "Export"]
    )

    with image_tab:
        fig = plot_bounding_boxes_go(st.session_state["image_path"], result.get("objects", []))
        st.plotly_chart(fig, use_container_width=True)

    with inspection_tab:
        st.subheader("Unrecognized Regions")
        unrecognized = result.get("unrecognized_regions", [])
        st.dataframe(pd.DataFrame(unrecognized), use_container_width=True)

        st.subheader("Misrecognized Objects")
        misrecognized = result.get("misrecognized", [])
        st.dataframe(pd.DataFrame(misrecognized), use_container_width=True)

        st.subheader("Validation Summary")
        st.json(result.get("validation_summary", {}))

    with graph_tab:
        graph_payload = result.get("connectivity_graph", {})
        st.plotly_chart(_plot_graph(graph_payload), use_container_width=True)
        st.json(graph_payload.get("metadata", {}))

    with export_tab:
        _json_download("Download enriched JSON", result, "enriched_pid_inspection.json")
        st.download_button(
            "Download objects CSV",
            data=_csv_bytes(result.get("objects", [])),
            file_name="objects.csv",
            mime="text/csv",
        )
        graph = nx.DiGraph()
        for node in result.get("connectivity_graph", {}).get("nodes", []):
            graph.add_node(node["id"], **{k: v for k, v in node.items() if k != "id"})
        for edge in result.get("connectivity_graph", {}).get("edges", []):
            graph.add_edge(edge["source"], edge["target"], **edge)
        graphml = "\n".join(nx.generate_graphml(graph)).encode("utf-8")
        st.download_button("Download GraphML", data=graphml, file_name="connectivity.graphml")

        st.subheader("Raw enriched JSON")
        st.json(result)


if __name__ == "__main__":
    main()
