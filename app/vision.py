"""Transparent computer-vision baseline for Tailora's measurement MVP.

This is a classical CV baseline, not a trained production model. Every result
contains quality/confidence information so callers cannot mistake it for truth.
"""
from dataclasses import dataclass
from io import BytesIO
import csv
import math
import os
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageOps
from .openrouter_vision import analyse_with_openrouter
from .multiview import multiview_chest
from .validation_pipeline import apply_type_calibration
from .garment_segmentation import segment_garment


ALLOWED_TYPES = {"shirt", "tshirt", "jacket", "dress", "auto"}
GARMENT_PROFILES = {
    "shirt": {"length": .72, "chest_flat": .76, "chest_worn": .68, "waist": .62, "shoulder": .74, "sleeve_x": .42, "sleeve_y": .38},
    "tshirt": {"length": .68, "chest_flat": .78, "chest_worn": .70, "waist": .66, "shoulder": .76, "sleeve_x": .26, "sleeve_y": .18},
    "jacket": {"length": .78, "chest_flat": .82, "chest_worn": .74, "waist": .70, "shoulder": .80, "sleeve_x": .46, "sleeve_y": .40},
    "dress": {"length": .96, "chest_flat": .72, "chest_worn": .66, "waist": .55, "shoulder": .66, "sleeve_x": .30, "sleeve_y": .24},
}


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


def analyse_frame(image: np.ndarray, specialist_mask: np.ndarray | None = None) -> FrameAnalysis:
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    brightness = float(gray.mean())
    if specialist_mask is not None:
        fg = specialist_mask.copy()
    else:
        # GrabCut supplies a zero-shot fallback when the specialist is unavailable.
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


def _landmark_quality(points: dict[str, np.ndarray], width: int, height: int) -> tuple[int, list[str]]:
    score, warnings = 100, []
    shoulder_span = None
    if "left_shoulder" in points and "right_shoulder" in points:
        shoulder_span = abs(float(points["right_shoulder"][0] - points["left_shoulder"][0])) / width
        shoulder_slope = abs(float(points["right_shoulder"][1] - points["left_shoulder"][1])) / height
        if shoulder_span < .10:
            score -= 35; warnings.append("Shoulder landmarks are too close together")
        if shoulder_slope > .16:
            score -= 20; warnings.append("Garment appears tilted or perspective-heavy")
    if "left_armpit" in points and "right_armpit" in points and shoulder_span is not None:
        pit_span = abs(float(points["right_armpit"][0] - points["left_armpit"][0])) / width
        if not .55 <= pit_span / max(shoulder_span, .01) <= 1.9:
            score -= 30; warnings.append("Chest landmarks look inconsistent")
    if sum(1 for name in points if name.endswith("_cuff")) == 0:
        score -= 15; warnings.append("Sleeve cuff landmarks are missing")
    if not {"left_hem", "right_hem"} & set(points):
        score -= 15; warnings.append("Hem landmarks are missing")
    return max(score, 0), warnings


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


def _landmarks(foundation: dict | None, width: int, height: int) -> dict[str, np.ndarray]:
    if not foundation: return {}
    return {item["name"].lower(): np.array([item["x"] * width, item["y"] * height], dtype=np.float32)
            for item in foundation.get("visible_landmarks", [])
            if 0 <= item.get("x", -1) <= 1 and 0 <= item.get("y", -1) <= 1}


def _rectified_landmarks(points: dict[str, np.ndarray]) -> tuple[dict[str, np.ndarray], bool]:
    names = ("left_shoulder", "right_shoulder", "right_hem", "left_hem")
    if not all(name in points for name in names): return points, False
    source = np.array([points[name] for name in names], dtype=np.float32)
    top = np.linalg.norm(source[1] - source[0]); bottom = np.linalg.norm(source[2] - source[3])
    height = (np.linalg.norm(source[3] - source[0]) + np.linalg.norm(source[2] - source[1])) / 2
    width = (top + bottom) / 2
    target = np.array([[0,0],[width,0],[width,height],[0,height]], dtype=np.float32)
    matrix = cv2.getPerspectiveTransform(source, target)
    transformed = {}
    for name, point in points.items():
        transformed[name] = cv2.perspectiveTransform(point.reshape(1,1,2), matrix).reshape(2)
    return transformed, True


def _sleeve_from_landmarks(points: dict[str, np.ndarray], px_to_cm: float) -> float | None:
    candidates = []
    for side in ("left", "right"):
        shoulder, elbow, cuff = (points.get(f"{side}_{part}") for part in ("shoulder", "elbow", "cuff"))
        if shoulder is not None and cuff is not None:
            distance = np.linalg.norm(shoulder-cuff) if elbow is None else np.linalg.norm(shoulder-elbow)+np.linalg.norm(elbow-cuff)
            verticality = abs(float(cuff[1] - shoulder[1])) / max(float(np.linalg.norm(shoulder - cuff)), 1.0)
            candidates.append((float(distance * px_to_cm), verticality))
    if not candidates:
        return None
    # Prefer the less foreshortened sleeve when only one side is clearly visible.
    candidates.sort(key=lambda item: item[1], reverse=True)
    values = [value for value, _ in candidates[:2]]
    return float(np.median(values))


def _torso_from_landmarks(points: dict[str, np.ndarray], px_to_cm: float) -> tuple[float | None, float | None]:
    chest = None
    if "left_armpit" in points and "right_armpit" in points:
        chest = float(np.linalg.norm(points["left_armpit"] - points["right_armpit"]) * px_to_cm * 2)
    length = None
    if "collar_center" in points and ("left_hem" in points or "right_hem" in points):
        hems = [points[name] for name in ("left_hem", "right_hem") if name in points]
        hem = np.mean(hems, axis=0)
        length = float(np.linalg.norm(points["collar_center"] - hem) * px_to_cm)
    return chest, length


def _silhouette_measurements(bw: int, bh: int, px_to_cm: float, garment_type: str, photo_style: str) -> dict[str, float]:
    profile = GARMENT_PROFILES[garment_type]
    visible_w, visible_h = bw * px_to_cm, bh * px_to_cm
    wrap_factor = 2.0 if photo_style == "flat" else 1.82
    chest_ratio = profile["chest_flat"] if photo_style == "flat" else profile["chest_worn"]
    return {
        "Chest circumference": visible_w * wrap_factor * chest_ratio,
        "Waist circumference": visible_w * wrap_factor * profile["waist"],
        "Shoulder width": visible_w * profile["shoulder"],
        "Garment length": visible_h * profile["length"],
        "Sleeve length": math.hypot(visible_w * profile["sleeve_x"], visible_h * profile["sleeve_y"]),
    }


def _landmark_coverage(points: dict[str, np.ndarray]) -> float:
    expected = {"left_shoulder", "right_shoulder", "left_armpit", "right_armpit",
                "left_cuff", "right_cuff", "left_hem", "right_hem", "collar_center"}
    return len(expected & set(points)) / len(expected)


def _safe_refinement(baseline: float, candidate: float | None, tolerance: float = .25) -> tuple[float, bool]:
    """Accept landmark geometry only when it agrees with the silhouette envelope."""
    if candidate is None or baseline <= 0:
        return baseline, False
    ratio = candidate / baseline
    return (candidate, True) if 1 - tolerance <= ratio <= 1 + tolerance else (baseline, False)


def estimate(files: list[tuple[bytes, str]], wearer_height_cm: float,
             photo_style: str, requested_type: str,
             marker_size_cm: float | None = None,
             apply_statistical_correction: bool = True) -> dict:
    if not 120 <= wearer_height_cm <= 220: raise ValueError("Wearer height must be 120–220 cm")
    frames = []
    for data, content_type in files:
        frames.extend(decode_video(data) if content_type.startswith("video/") else [decode_image(data)])
    segmentations = [segment_garment(f, photo_style) for f in frames]
    analyses = [analyse_frame(f, segmentation.mask)
                for f, segmentation in zip(frames, segmentations)]
    foundation = analyse_with_openrouter(frames, requested_type, photo_style)
    best = max(analyses, key=lambda a: _quality(a)[0])
    best_index = analyses.index(best)
    best_segmentation = segmentations[best_index]
    quality, warnings = _quality(best)
    _, _, bw, bh = best.bbox
    aspect = bh / max(bw, 1)
    detected = foundation.get("garment_type") if foundation and foundation.get("garment_type") != "unknown" else requested_type
    if requested_type == "auto":
        detected = "dress" if aspect > 1.85 else "jacket" if aspect < 1.12 else "shirt"

    # Pixel-derived silhouette ratios calibrated by known wearer height.
    # Perspective and loose fabric remain major error sources.
    marker_scale = detect_aruco_scale(frames[best_index], marker_size_cm)
    px_to_cm = marker_scale or (wearer_height_cm / (best.height * .92) if photo_style == "worn" else wearer_height_cm / best.height)
    visible_w = bw * px_to_cm
    values = _silhouette_measurements(bw, bh, px_to_cm, detected, photo_style)
    original_landmarks = _landmarks(foundation, best.width, best.height)
    landmark_quality, landmark_warnings = _landmark_quality(original_landmarks, best.width, best.height)
    landmark_points, perspective_corrected = _rectified_landmarks(original_landmarks)
    # Sleeve cuffs usually sit outside the torso quadrilateral, so applying the
    # torso homography to them can dramatically exaggerate sleeve length.
    landmark_sleeve = _sleeve_from_landmarks(original_landmarks, px_to_cm)
    landmark_chest, landmark_length = _torso_from_landmarks(landmark_points, px_to_cm)
    # Sleeves legitimately diverge more from the coarse diagonal silhouette
    # estimate, especially for short sleeves and dropped shoulders.
    values["Sleeve length"], sleeve_landmarks_used = _safe_refinement(values["Sleeve length"], landmark_sleeve, tolerance=.75)
    values["Chest circumference"], chest_landmarks_used = _safe_refinement(values["Chest circumference"], landmark_chest)
    values["Garment length"], length_landmarks_used = _safe_refinement(values["Garment length"], landmark_length)
    multiview_used = False
    view_consistency = None
    if photo_style == "worn" and len(analyses) >= 2:
        front, side = analyses[0], analyses[1]
        front_scale = wearer_height_cm / (front.height * .92)
        side_scale = wearer_height_cm / (side.height * .92)
        values["Chest circumference"] = multiview_chest(front.bbox, side.bbox, front_scale, side_scale)
        multiview_used = True
        heights = [a.bbox[3] / a.height for a in analyses]
        view_consistency = round(max(0.0, 1.0 - float(np.std(heights)) * 4), 3)
    warnings = list(dict.fromkeys(warnings + (foundation.get("quality_issues", []) if foundation else []) + landmark_warnings))
    foundation_confidence = float((foundation or {}).get("confidence", 0.45 if not foundation else 0))
    usable_landmarks = _landmark_coverage(original_landmarks)
    confidence_score = min(quality, int(foundation_confidence * 100), landmark_quality if original_landmarks else 60)
    if confidence_score >= 72 and usable_landmarks >= .55:
        confidence = "High" if len(analyses) >= 2 or marker_scale else "Medium"
    elif confidence_score >= 45:
        confidence = "Medium" if len(analyses) >= 2 else "Low"
    else:
        confidence = "Low"
    uncertainty = 4 if confidence == "High" else 6 if confidence == "Medium" else 12
    calibration_model = os.getenv("CALIBRATION_MODEL_PATH")
    corrections_applied = False
    if apply_statistical_correction and calibration_model and Path(calibration_model).exists():
        name_map = {"Chest circumference":"chest", "Waist circumference":"waist",
                    "Shoulder width":"shoulder", "Garment length":"length", "Sleeve length":"sleeve"}
        values = {name: apply_type_calibration(name_map[name], value, detected, calibration_model)
                  for name, value in values.items()}
        corrections_applied = True
    return {
        "garment_type": detected,
        "fit": foundation["fit"] if foundation and foundation.get("fit") != "unknown" else ("oversized" if visible_w / wearer_height_cm > .45 else "slim" if visible_w / wearer_height_cm < .34 else "regular"),
        "quality_score": quality,
        "warnings": warnings,
        "frames_analysed": len(analyses),
        "calibration": "aruco_marker" if marker_scale else "wearer_height",
        "multiview_geometry": multiview_used,
        "view_consistency": view_consistency,
        "perspective_corrected": perspective_corrected,
        "landmark_quality": landmark_quality,
        "landmark_coverage": round(usable_landmarks, 3),
        "measurement_confidence_score": confidence_score,
        "landmarks": [
            {"name": name, "x": round(float(point[0] / best.width), 5),
             "y": round(float(point[1] / best.height), 5)}
            for name, point in original_landmarks.items()
        ],
        "geometry": {"px_to_cm": round(float(px_to_cm), 7),
                     "image_width": best.width, "image_height": best.height},
        "sleeve_method": "landmark_path" if sleeve_landmarks_used else "silhouette_fallback",
        "chest_method": "armpit_landmarks" if chest_landmarks_used else "silhouette_fallback",
        "length_method": "collar_hem_landmarks" if length_landmarks_used else "silhouette_fallback",
        "measurements": [{"name": k, "value_cm": round(v, 1), "confidence": confidence,
                          "uncertainty_cm": uncertainty} for k, v in values.items()],
        "method": "classical_cv_baseline_v1",
        "foundation_model": foundation,
        "vision_provider": "openrouter" if foundation else "opencv_fallback",
        "segmentation_provider": best_segmentation.provider,
        "segmentation_confidence": round(best_segmentation.confidence, 3),
        "segmentation_coverage": round(best_segmentation.coverage, 3),
        "production_ready": False,
        "statistical_correction": corrections_applied,
        "correction_model": Path(calibration_model).name if corrections_applied else None,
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
