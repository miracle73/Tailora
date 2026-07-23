import numpy as np
from app.vision import _rectified_landmarks, _safe_refinement, _sleeve_from_landmarks, _torso_from_landmarks


def test_sleeve_uses_shoulder_elbow_cuff_path():
    points = {"left_shoulder":np.array([0.,0.]), "left_elbow":np.array([3.,4.]), "left_cuff":np.array([6.,8.])}
    assert _sleeve_from_landmarks(points, 2) == 20


def test_perspective_quad_is_rectified():
    points = {"left_shoulder":np.array([10.,0.]), "right_shoulder":np.array([90.,0.]),
              "right_hem":np.array([80.,100.]), "left_hem":np.array([20.,100.])}
    corrected, used = _rectified_landmarks(points)
    assert used and abs(corrected["left_hem"][0]) < .01


def test_torso_uses_armpits_and_collar_to_hem():
    points = {"left_armpit":np.array([10.,20.]), "right_armpit":np.array([50.,20.]),
              "collar_center":np.array([30.,0.]), "left_hem":np.array([10.,100.]), "right_hem":np.array([50.,100.])}
    chest, length = _torso_from_landmarks(points, .5)
    assert chest == 40 and length == 50


def test_unsafe_landmark_refinement_is_rejected():
    assert _safe_refinement(50, 90) == (50, False)
    assert _safe_refinement(50, 55) == (55, True)
