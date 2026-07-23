from fastapi.testclient import TestClient
from app.main import app
from app.models import PatternRequest
from app.pattern_engine import draft

PAYLOAD = {"measurements": {"neck": 39, "chest": 100, "waist": 88,
    "shoulder_width": 46, "arm_length": 64, "bicep": 34, "back_length": 78},
    "template_id": "classic_dress_shirt", "fit": "regular"}


def test_pattern_is_complete_and_deterministic():
    a = draft(PatternRequest.model_validate(PAYLOAD))
    b = draft(PatternRequest.model_validate(PAYLOAD))
    assert a.pattern_id == b.pattern_id
    assert {p.name for p in a.pieces} == {"front", "back", "sleeve", "collar", "cuff"}
    assert "<svg" in a.svg


def test_api_rejects_bad_measurements():
    bad = {**PAYLOAD, "measurements": {**PAYLOAD["measurements"], "chest": 20}}
    assert TestClient(app).post("/patterns", json=bad).status_code == 422


def test_frontend_is_served():
    response = TestClient(app).get("/")
    assert response.status_code == 200
    assert "Estimate measurements" in response.text


def test_private_beta_password(monkeypatch):
    monkeypatch.setenv("BETA_PASSWORD", "secret")
    client = TestClient(app)
    assert client.get("/").status_code == 401
    assert client.get("/", auth=("tailora", "secret")).status_code == 200
