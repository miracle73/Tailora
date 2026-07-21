from io import BytesIO
import cv2
import numpy as np
from fastapi.testclient import TestClient
from app.main import app
from app.vision import validation_metrics


def garment_image() -> bytes:
    image = np.full((700, 500, 3), 245, np.uint8)
    # High-contrast shirt-like silhouette with sleeves.
    points = np.array([[170,100],[330,100],[390,190],[335,230],
                       [330,590],[170,590],[165,230],[110,190]])
    cv2.fillPoly(image, [points], (35, 70, 130))
    cv2.line(image, (250,100), (250,590), (230,230,230), 4)
    ok, encoded = cv2.imencode(".jpg", image)
    assert ok
    return encoded.tobytes()


def test_photo_estimation_endpoint(monkeypatch):
    monkeypatch.setattr("app.vision.analyse_with_openrouter", lambda *args: None)
    response = TestClient(app).post(
        "/api/estimate",
        files={"files": ("shirt.jpg", garment_image(), "image/jpeg")},
        data={"wearer_height_cm": "175", "photo_style": "flat", "garment_type": "shirt"},
    )
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["method"] == "classical_cv_baseline_v1"
    assert result["production_ready"] is False
    assert len(result["measurements"]) == 5


def test_validation_metrics_are_correct():
    result = validation_metrics([{"chest": 102}], [{"chest": 100}])
    assert result["chest"]["mae_cm"] == 2
    assert result["chest"]["rmse_cm"] == 2


def test_multiple_views_are_analysed(monkeypatch):
    monkeypatch.setattr("app.vision.analyse_with_openrouter", lambda *args: None)
    image = garment_image()
    response = TestClient(app).post("/api/estimate",
        files=[("files", ("front.jpg", image, "image/jpeg")),
               ("files", ("back.jpg", image, "image/jpeg"))],
        data={"wearer_height_cm":"175", "photo_style":"flat", "garment_type":"shirt"})
    assert response.status_code == 200
    assert response.json()["frames_analysed"] == 2
