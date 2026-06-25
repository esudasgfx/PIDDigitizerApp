# P&ID Inspection App

Standalone Python application for professional P&ID digitization quality inspection.

The app combines Gemini-based object detection with the two-stage inspection framework from Kim et al. (2025), "Automated inspection of P&ID object recognition using deep learning":

1. **Unrecognized Object Inspection**: binarize/invert the drawing, mask recognized boxes, generate overlapping patches, and classify non-empty patches with Gemini.
2. **Misrecognized Object Inspection**: verify symbol classes, correct text/OCR, detect split text boxes, and apply line-symbol intersection-case rules.
3. **Topology Validation**: build a `networkx.DiGraph`, detect dangling connections, duplicate tags, missing line numbers, missing numeric suffixes, and low-confidence items.

## Structure

```text
PandD_Inspection_App/
├── .env.example
├── requirements.txt
├── main.py
├── config.py
├── detection/
│   ├── __init__.py
│   ├── gemini_client.py
│   └── plot_bbox.py
├── inspection/
│   ├── __init__.py
│   ├── unrecognized.py
│   ├── misrecognized.py
│   ├── text_split.py
│   └── graph.py
├── dashboard/
│   └── streamlit_app.py
└── tests/
    └── test_inspection.py
```

## Setup

```bash
cd PandD_Inspection_App
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set `GEMINI_API_KEY`.

## CLI Usage

Run from `PandD_Inspection_App/`:

```bash
python main.py --image /path/to/pid.png --output enriched_output.json
```

Use an existing digitization JSON:

```bash
python main.py \
  --image /path/to/pid.png \
  --input_json /path/to/initial_digitization.json \
  --output enriched_output.json \
  --visualization overlay.png
```

Offline geometry/text-position checks only:

```bash
python main.py --image /path/to/pid.png --input_json initial.json --skip-gemini-inspection
```

If no JSON is supplied, the CLI runs Gemini class-based detection using default classes from `config.py`.

## Streamlit Dashboard

```bash
streamlit run dashboard/streamlit_app.py
```

Dashboard tabs:

- **Image**: Plotly bounding box overlay colored by confidence.
- **Inspection Results**: unrecognized regions, misrecognition flags, and validation summary.
- **Topology Graph**: interactive `networkx` graph rendered with Plotly.
- **Export**: enriched JSON, objects CSV, and GraphML downloads.

## Input JSON Notes

The pipeline accepts flexible JSON from an upstream digitizer. Preferred object fields:

```json
{
  "objects": [
    {
      "id": "V-101",
      "label": "valve",
      "kind": "symbol",
      "box_2d": [100, 200, 160, 260],
      "confidence": 0.91,
      "tag": "V-101"
    }
  ],
  "lines": [
    {
      "source_tag": "P-101",
      "destination_tag": "V-101",
      "line_number_tag": "10-P-1001"
    }
  ]
}
```

Gemini detector boxes use `[y1, x1, y2, x2]` normalized to `0-1000`. Objects produced by inspection patches include `"bbox_units": "pixels"`.

## Paper Thresholds

Defaults in `config.py` follow Kim et al. Table 6:

| Parameter | Value |
| --- | --- |
| Inspection patch size | 300 x 200 px |
| Stride | 150 x 100 px |
| Symbol threshold | 0.80 |
| Line threshold | 0.90 |
| Arrow threshold | 0.90 |
| Text height low/high | 45 / 55 px |
| Text split distance | 25 px |
| Line length inside symbol threshold | 5 px |

## Testing

```bash
cd PandD_Inspection_App
pytest
```

The test suite includes OpenCV-drawn dummy cases for Section 5.3 line-symbol intersection rules.
