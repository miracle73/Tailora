"""Transparent computer-vision baseline for Tailora's measurement MVP.

This is a classical CV baseline, not a trained production model. Every result
contains quality/confidence information so callers cannot mistake it for truth.
"""
from dataclasses import dataclass
from io import BytesIO
import csv
import math

import cv2
import numpy as np
from PIL import Image, ImageOps
from .openrouter_vision import analyse_with_openrouter


ALLOWED_TYPES = {"shirt", "tshirt", "jacket", "dress", "auto"}


@dataclass
class FrameAnalysis:
    width: int
    height: int
    bbox: tuple[int, int, int, int]
    blur: float
    brightness: float
    coverage: float
    symmetry: float


def decode_image(data: bytes) -> np.ndarray:
    try:
        image = ImageOps.exif_transpose(Image.open(BytesIO(data))).convert("RGB")
    except Exception as exc:
        raise ValueError("One uploaded file is not a readable image") from exc
    if image.width < 320 or image.height < 320:
        raise ValueError("Images must be at least 320 × 320 pixels")
    image.thumbnail((1600, 1600))
    return cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)


def decode_video(data: bytes) -> list[np.ndarray]:
    import os, tempfile
    path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as f:
            f.write(data); path = f.name
        cap = cv2.VideoCapture(path)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count <= 0:
            raise ValueError("The video could not be decoded")
        frames = []
        for index in np.linspace(0, count - 1, min(5, count), dtype=int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index)); ok, frame = cap.read()
            if ok: frames.append(frame)
        cap.release()
        if not frames: raise ValueError("No usable video frames were found")
        return frames
    finally:
        if path and os.path.exists(path): os.unlink(path)


def analyse_frame(image: np.ndarray) -> FrameAnalysis:
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    # GrabCut supplies a useful zero-shot foreground baseline for uncluttered photos.
    mask = np.zeros((h, w), np.uint8)
    margin_x, margin_y = max(2, int(w * .04)), max(2, int(h * .04))
    cv2.grabCut(image, mask, (margin_x, margin_y, w-2*margin_x, h-2*margin_y),
                None, None, 4, cv2.GC_INIT_WITH_RECT)
    fg = np.where((mask == 1) | (mask == 3), 255, 0).astype("uint8")
    fg = cv2.morphologyEx(fg, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    contours, _ = cv2.findContours(fg, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("No clear garment/person silhouette was detected")
    x, y, bw, bh = cv2.boundingRect(max(contours, key=cv2.contourArea))
    coverage = bw * bh / (w * h)
    roi = fg[y:y+bh, x:x+bw]
    left = roi[:, :roi.shape[1]//2]
    right = cv2.flip(roi[:, -left.shape[1]:], 1)
    symmetry = float(np.mean(left == right)) if left.size else 0
    return FrameAnalysis(w, h, (x, y, bw, bh), blur, brightness, coverage, symmetry)


def _quality(a: FrameAnalysis) -> tuple[int, list[str]]:
    score, warnings = 100, []
    if a.blur < 70: score -= 30; warnings.append("Photo appears blurry")
    if not 45 <= a.brightness <= 215: score -= 25; warnings.append("Lighting is too dark or bright")
    if not .18 <= a.coverage <= .88: score -= 25; warnings.append("Keep the full subject centred in frame")
    if a.symmetry < .62: score -= 15; warnings.append("Pose/background makes the outline uncertain")
    return max(score, 10), warnings


def detect_aruco_scale(image: np.ndarray, marker_size_cm: float | None) -> float | None:
    """Return centimetres per pixel from a visible 4x4 ArUco marker."""
    if not marker_size_cm or marker_size_cm <= 0 or not hasattr(cv2, "aruco"):
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    dictionary = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    corners, ids, _ = cv2.aruco.detectMarkers(gray, dictionary)
    if ids is None or not corners:
        return None
    pts = corners[0].reshape(4, 2)
    sides = [np.linalg.norm(pts[i] - pts[(i + 1) % 4]) for i in range(4)]
    side_px = float(np.mean(sides))
    return marker_size_cm / side_px if side_px > 1 else None


def estimate(files: list[tuple[bytes, str]], wearer_height_cm: float,
             photo_style: str, requested_type: str,
             marker_size_cm: float | None = None) -> dict:
    if not 120 <= wearer_height_cm <= 220: raise ValueError("Wearer height must be 120–220 cm")
    frames = []
    for data, content_type in files:
        frames.extend(decode_video(data) if content_type.startswith("video/") else [decode_image(data)])
    analyses = [analyse_frame(f) for f in frames]
    foundation = analyse_with_openrouter(frames, requested_type, photo_style)
    best = max(analyses, key=lambda a: _quality(a)[0])
    quality, warnings = _quality(best)
    _, _, bw, bh = best.bbox
    aspect = bh / max(bw, 1)
    detected = foundation.get("garment_type") if foundation and foundation.get("garment_type") != "unknown" else requested_type
    if requested_type == "auto":
        detected = "dress" if aspect > 1.85 else "jacket" if aspect < 1.12 else "shirt"

    # Pixel-derived silhouette ratios calibrated by known wearer height.
    # Perspective and loose fabric remain major error sources.
    marker_scale = detect_aruco_scale(frames[analyses.index(best)], marker_size_cm)
    px_to_cm = marker_scale or (wearer_height_cm / (best.height * .92) if photo_style == "worn" else wearer_height_cm / best.height)
    visible_w, visible_h = bw * px_to_cm, bh * px_to_cm
    flat_factor = 2.0 if photo_style == "flat" else 1.82
    type_length = {"dress": 1.0, "jacket": .78, "shirt": .72, "tshirt": .68}[detected]
    values = {
        "Chest circumference": visible_w * flat_factor * .72,
        "Waist circumference": visible_w * flat_factor * .62,
        "Shoulder width": visible_w * .74,
        "Garment length": visible_h * type_length,
        "Sleeve length": math.hypot(visible_w * .38, visible_h * .43),
    }
    confidence = "Medium" if quality >= 75 and len(analyses) >= 2 else "Low"
    uncertainty = 5 if confidence == "Medium" else 10
    return {
        "garment_type": detected,
        "fit": foundation["fit"] if foundation and foundation.get("fit") != "unknown" else ("oversized" if visible_w / wearer_height_cm > .45 else "slim" if visible_w / wearer_height_cm < .34 else "regular"),
        "quality_score": quality,
        "warnings": list(dict.fromkeys(warnings)),
        "frames_analysed": len(analyses),
        "calibration": "aruco_marker" if marker_scale else "wearer_height",
        "measurements": [{"name": k, "value_cm": round(v, 1), "confidence": confidence,
                          "uncertainty_cm": uncertainty} for k, v in values.items()],
        "method": "classical_cv_baseline_v1",
        "foundation_model": foundation,
        "vision_provider": "openrouter" if foundation else "opencv_fallback",
        "production_ready": False,
    }


def validation_metrics(predictions: list[dict], truth: list[dict]) -> dict:
    """Calculate per-measurement MAE/RMSE for a labelled validation set."""
    errors: dict[str, list[float]] = {}
    for pred, actual in zip(predictions, truth):
        for name, value in actual.items():
            if name in pred: errors.setdefault(name, []).append(float(pred[name]) - float(value))
    return {name: {"count": len(es), "mae_cm": round(sum(abs(e) for e in es)/len(es), 3),
                   "rmse_cm": round(math.sqrt(sum(e*e for e in es)/len(es)), 3)}
            for name, es in errors.items() if es}
