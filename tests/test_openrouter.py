import json
import numpy as np
from app.openrouter_vision import analyse_with_openrouter


def test_openrouter_structured_response(monkeypatch):
    result = {"garment_type":"shirt", "photo_style":"flat", "fit":"regular",
              "confidence":.8, "visible_landmarks":[], "quality_issues":[]}
    class Response:
        def raise_for_status(self): pass
        def json(self): return {"model":"test/model", "choices":[{"message":{"content":json.dumps(result)}}]}
    class Client:
        def __init__(self, **kwargs): pass
        def __enter__(self): return self
        def __exit__(self, *args): pass
        def post(self, *args, **kwargs): return Response()
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-key")
    monkeypatch.setattr("app.openrouter_vision.httpx.Client", Client)
    output = analyse_with_openrouter([np.zeros((400,400,3), dtype=np.uint8)], "auto", "flat")
    assert output["garment_type"] == "shirt"
    assert output["model"] == "test/model"
