import numpy as np
from app.multiview import ellipse_circumference, triangulate_landmarks


def test_ellipse_circumference_is_plausible():
    assert 90 < ellipse_circumference(40, 25) < 110


def test_triangulation_recovers_known_point():
    p1 = np.array([[1000,0,0,0],[0,1000,0,0],[0,0,1,0]], dtype=float)
    p2 = np.array([[1000,0,0,-1000],[0,1000,0,0],[0,0,1,0]], dtype=float)
    a = np.array([[0.,0.], [100.,0.]])
    b = np.array([[-200.,0.], [-100.,0.]])
    points = triangulate_landmarks(a, b, p1, p2)
    assert np.allclose(points[:, 2], 5, atol=.01)
