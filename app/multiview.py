"""Geometry helpers for calibrated front/side garment views."""
import math
import cv2
import numpy as np


def ellipse_circumference(front_width_cm: float, side_depth_cm: float) -> float:
    """Ramanujan approximation from orthogonal front width and side depth."""
    a, b = front_width_cm / 2, side_depth_cm / 2
    h = ((a - b) ** 2) / ((a + b) ** 2)
    return math.pi * (a + b) * (1 + 3*h / (10 + math.sqrt(4 - 3*h)))


def triangulate_landmarks(points_a: np.ndarray, points_b: np.ndarray,
                          projection_a: np.ndarray, projection_b: np.ndarray) -> np.ndarray:
    """Triangulate matching 2D landmarks from calibrated camera matrices."""
    if points_a.shape != points_b.shape or points_a.ndim != 2 or points_a.shape[1] != 2:
        raise ValueError("Matching landmark arrays must have shape (N, 2)")
    homogeneous = cv2.triangulatePoints(projection_a, projection_b,
                                        points_a.T.astype(float), points_b.T.astype(float))
    return (homogeneous[:3] / homogeneous[3]).T


def multiview_chest(front_bbox, side_bbox, front_scale: float, side_scale: float) -> float:
    front_width = front_bbox[2] * front_scale * .72
    side_depth = side_bbox[2] * side_scale * .52
    return ellipse_circumference(front_width, side_depth)
