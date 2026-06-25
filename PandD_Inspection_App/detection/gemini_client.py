"""Gemini-based P&ID object detection utilities.

This module preserves the original Gemini + instructor workflow concept while
wrapping it in a standalone, testable API. Network calls are lazy: importing this
module does not require an API key, and inspection tests can inject/fake these
functions.
"""

from __future__ import annotations

import base64
import io
import json
import logging
import os
from pathlib import Path
from typing import Iterable, Literal

from PIL import Image
from pydantic import BaseModel, Field, field_validator

try:  # Optional at import time; required only for API calls.
    from google import genai
    from google.genai import types as genai_types
except Exception:  # pragma: no cover - exercised only in missing dependency envs
    genai = None
    genai_types = None

try:  # Instructor is preferred when available, but the SDK fallback is robust.
    import instructor
except Exception:  # pragma: no cover
    instructor = None

from config import settings

logger = logging.getLogger(__name__)


class BoundingBox(BaseModel):
    """A single P&ID detection with Gemini-normalized coordinates."""

    label: str = Field(..., description="Detected class label.")
    box_2d: list[float] = Field(
        ...,
        min_length=4,
        max_length=4,
        description="Bounding box as [y1, x1, y2, x2], normalized to 0-1000.",
    )
    confidence: float = Field(1.0, ge=0.0, le=1.0)

    @field_validator("box_2d")
    @classmethod
    def validate_box(cls, value: list[float]) -> list[float]:
        if len(value) != 4:
            raise ValueError("box_2d must contain [y1, x1, y2, x2]")
        y1, x1, y2, x2 = [float(v) for v in value]
        if y2 < y1 or x2 < x1:
            raise ValueError("box_2d coordinates must be ordered")
        return [y1, x1, y2, x2]


class BBoxList(BaseModel):
    """Structured response model for object detections."""

    objects: list[BoundingBox] = Field(default_factory=list)


class PatchClassification(BaseModel):
    """Gemini patch classifier response."""

    contains_unrecognized: bool
    label: str | None = None
    confidence: float = Field(0.0, ge=0.0, le=1.0)
    rationale: str | None = None


class SymbolVerification(BaseModel):
    """Gemini symbol verifier response."""

    correct_label: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    rationale: str | None = None


class TextCorrection(BaseModel):
    """Gemini OCR/text correction response."""

    corrected_text: str
    confidence: float = Field(..., ge=0.0, le=1.0)
    rationale: str | None = None


def convert_image2bs64(image_path: str | Path, size: tuple[int, int] = (640, 640)) -> str:
    """Resize an image to 640 x 640 and return it as a base64 PNG string."""

    with Image.open(image_path) as image:
        image = image.convert("RGB")
        image.thumbnail(size)
        canvas = Image.new("RGB", size, "white")
        left = (size[0] - image.width) // 2
        top = (size[1] - image.height) // 2
        canvas.paste(image, (left, top))
        buffer = io.BytesIO()
        canvas.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("utf-8")


def _image_to_png_bytes(image: Image.Image | str | Path, resize_to: tuple[int, int] | None = None) -> bytes:
    if isinstance(image, (str, Path)):
        pil_image = Image.open(image).convert("RGB")
    else:
        pil_image = image.convert("RGB")
    if resize_to:
        pil_image.thumbnail(resize_to)
        canvas = Image.new("RGB", resize_to, "white")
        canvas.paste(pil_image, ((resize_to[0] - pil_image.width) // 2, (resize_to[1] - pil_image.height) // 2))
        pil_image = canvas
    buffer = io.BytesIO()
    pil_image.save(buffer, format="PNG")
    return buffer.getvalue()


def _strip_json_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip() == "```":
            lines = lines[:-1]
        return "\n".join(lines).strip()
    return text


def _parse_response_model(response_model: type[BaseModel], text: str) -> BaseModel:
    payload = json.loads(_strip_json_fences(text))
    return response_model.model_validate(payload)


def _api_key() -> str:
    api_key = settings.gemini_api_key or os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise RuntimeError("GEMINI_API_KEY is required for Gemini detection and inspection calls.")
    return api_key


def _generate_structured(
    response_model: type[BaseModel],
    prompt: str,
    image: Image.Image | str | Path,
    *,
    model: str | None = None,
) -> BaseModel:
    """Generate a structured Gemini response.

    The function first attempts instructor's GenAI integration. If the installed
    instructor version does not expose that API, it falls back to the official
    google-genai client and validates the returned JSON with Pydantic.
    """

    model_name = model or settings.gemini_model
    image_bytes = _image_to_png_bytes(image)
    b64_image = base64.b64encode(image_bytes).decode("utf-8")

    if instructor is not None and genai is not None:
        try:
            raw_client = genai.Client(api_key=_api_key())
            if hasattr(instructor, "from_genai"):
                client = instructor.from_genai(raw_client)
                return client.chat.completions.create(
                    model=model_name,
                    response_model=response_model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{b64_image}"},
                                },
                            ],
                        }
                    ],
                )
            if hasattr(instructor, "from_provider"):
                client = instructor.from_provider(f"google/{model_name}", api_key=_api_key())
                return client.chat.completions.create(
                    response_model=response_model,
                    messages=[
                        {
                            "role": "user",
                            "content": [
                                {"type": "text", "text": prompt},
                                {
                                    "type": "image_url",
                                    "image_url": {"url": f"data:image/png;base64,{b64_image}"},
                                },
                            ],
                        }
                    ],
                )
        except Exception as exc:
            logger.warning("Instructor Gemini call failed; falling back to google-genai: %s", exc)

    if genai is None or genai_types is None:
        raise RuntimeError("google-genai is not installed; install requirements.txt to call Gemini.")

    client = genai.Client(api_key=_api_key())
    response = client.models.generate_content(
        model=model_name,
        contents=[
            prompt,
            genai_types.Part.from_bytes(data=image_bytes, mime_type="image/png"),
        ],
        config=genai_types.GenerateContentConfig(response_mime_type="application/json"),
    )
    return _parse_response_model(response_model, response.text or "{}")


def detect_symbols(query: str, image_path: str | Path) -> BBoxList:
    """Detect objects using a natural-language query, preserving old behavior."""

    prompt = (
        "You are an expert P&ID digitization assistant. "
        f"{query}\n"
        "Return JSON with key 'objects'. Each object must include 'label', "
        "'box_2d' as [y1,x1,y2,x2] normalized to 0-1000, and 'confidence' from 0 to 1."
    )
    result = _generate_structured(BBoxList, prompt, image_path)
    return BBoxList.model_validate(result)


def detect_with_classes(image_path: str | Path, class_list: Iterable[str]) -> BBoxList:
    """Detect known P&ID classes and return boxes with confidence scores."""

    classes = ", ".join(sorted({klass.strip() for klass in class_list if klass.strip()}))
    prompt = (
        "Identify all P&ID symbols from the following classes: "
        f"{classes}. Return bounding boxes in [y1,x1,y2,x2] normalized to 0-1000, "
        "along with the class label and a confidence score (0-1). "
        "Include symbols, text boxes, line segments, arrows, and annotation symbols when visible. "
        "Return only JSON matching {'objects': [{'label': str, 'box_2d': [float,float,float,float], "
        "'confidence': float}]}."
    )
    result = _generate_structured(BBoxList, prompt, image_path)
    return BBoxList.model_validate(result)


def classify_patch(patch: Image.Image) -> PatchClassification:
    """Classify a patch as containing an unrecognized object or background/noise."""

    prompt = (
        "Does this P&ID inspection patch contain any unrecognized P&ID symbol, text, line, or arrow? "
        "Ignore blank background and isolated scan noise. Return JSON with "
        "'contains_unrecognized' (boolean), optional 'label', 'confidence' (0-1), and 'rationale'."
    )
    result = _generate_structured(PatchClassification, prompt, patch)
    return PatchClassification.model_validate(result)


def verify_symbol(crop: Image.Image, expected_classes: Iterable[str] | None = None) -> SymbolVerification:
    """Verify the symbol class for a cropped detection."""

    classes_text = ""
    if expected_classes:
        classes_text = " Choose from these classes when possible: " + ", ".join(expected_classes) + "."
    prompt = (
        "Inspect this cropped P&ID symbol and return the correct class label with confidence."
        f"{classes_text} Return JSON with 'correct_label', 'confidence', and optional 'rationale'."
    )
    result = _generate_structured(SymbolVerification, prompt, crop)
    return SymbolVerification.model_validate(result)


def correct_text(crop: Image.Image, original_text: str | None = None) -> TextCorrection:
    """Use Gemini as an OCR/text correction step for a cropped P&ID text box."""

    original = original_text or ""
    prompt = (
        "Read the P&ID text in this cropped image. Correct OCR mistakes while preserving engineering "
        f"tag formatting. Initially recognized text: {original!r}. "
        "Return JSON with 'corrected_text', 'confidence', and optional 'rationale'."
    )
    result = _generate_structured(TextCorrection, prompt, crop)
    return TextCorrection.model_validate(result)


def detection_to_dicts(detections: BBoxList | Iterable[BoundingBox | dict]) -> list[dict]:
    """Normalize Pydantic detections into plain dictionaries."""

    if isinstance(detections, BBoxList):
        items = detections.objects
    else:
        items = list(detections)
    normalized: list[dict] = []
    for item in items:
        if isinstance(item, BaseModel):
            normalized.append(item.model_dump())
        else:
            normalized.append(dict(item))
    return normalized


def label_kind(label: str) -> Literal["text", "line", "arrow", "annotation", "symbol"]:
    """Map a detector label to a broad inspection kind."""

    lowered = label.lower()
    if "text" in lowered or "tag" in lowered or "number" in lowered:
        return "text"
    if "arrow" in lowered:
        return "arrow"
    if "line" in lowered or "pipe" in lowered or "signal" in lowered:
        return "line"
    if any(token in lowered for token in ("annotation", "note", "cloud", "callout")):
        return "annotation"
    return "symbol"
