"""Garment-specific semantic segmentation with a transparent CV fallback."""
from dataclasses import dataclass
import os

import cv2
import numpy as np
from PIL import Image

MODEL_ID = os.getenv("GARMENT_SEGMENTATION_MODEL", "mattmdjaga/segformer_b2_clothes")
GARMENT_LABELS = {4, 7, 8, 14, 15}  # upper-clothes, dress, belt and arms
_processor = None
_model = None
_load_error: str | None = None


@dataclass
class SegmentationResult:
    mask: np.ndarray | None
    provider: str
    coverage: float
    confidence: float


def _load_model():
    global _processor, _model, _load_error
    if _processor is not None and _model is not None:
        return _processor, _model
    if _load_error is not None:
        return None, None
    try:
        from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation
        _processor = AutoImageProcessor.from_pretrained(MODEL_ID)
        _model = AutoModelForSemanticSegmentation.from_pretrained(MODEL_ID)
        _model.eval()
        return _processor, _model
    except Exception as exc:  # Optional model must never break the upload flow.
        _load_error = f"{type(exc).__name__}: {exc}"
        return None, None


def segment_garment(image_bgr: np.ndarray, photo_style: str = "worn") -> SegmentationResult:
    # ATR is a human-parsing dataset. Its clothing classes are reliable for
    # worn garments but the model is out-of-domain for most laid-flat listings.
    if photo_style == "flat":
        return SegmentationResult(None, "opencv_grabcut:flat_domain", 0.0, 0.0)
    processor, model = _load_model()
    if processor is None or model is None:
        return SegmentationResult(None, "opencv_grabcut", 0.0, 0.0)
    import torch
    import torch.nn.functional as functional

    rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
    inputs = processor(images=Image.fromarray(rgb), return_tensors="pt")
    with torch.inference_mode():
        logits = model(**inputs).logits
        logits = functional.interpolate(
            logits, size=image_bgr.shape[:2], mode="bilinear", align_corners=False
        )
        probabilities = logits.softmax(dim=1)
        labels = probabilities.argmax(dim=1)[0]
        garment = torch.zeros_like(labels, dtype=torch.bool)
        for label in GARMENT_LABELS:
            garment |= labels == label
        confidence_map = probabilities.max(dim=1).values[0]
        if garment.any():
            confidence = float(confidence_map[garment].mean().cpu())
        else:
            confidence = 0.0
        mask = (garment.cpu().numpy().astype("uint8") * 255)

    kernel = np.ones((7, 7), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    coverage = float(np.count_nonzero(mask) / mask.size)
    # Reject empty or scene-filling masks and let the proven fallback take over.
    if not .03 <= coverage <= .9:
        return SegmentationResult(None, "opencv_grabcut", coverage, confidence)
    return SegmentationResult(mask, f"segformer:{MODEL_ID}", coverage, confidence)


def model_status() -> dict:
    return {"model": MODEL_ID, "available": _load_error is None,
            "load_error": _load_error}
