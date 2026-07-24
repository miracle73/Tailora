import base64
import hashlib
import json
import os
from pathlib import Path

import cv2
import httpx


def _load_local_env() -> None:
    path = Path(__file__).parents[1] / ".env"
    if not path.exists(): return
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            os.environ.setdefault(key.strip(), value.strip().strip('"'))


_load_local_env()
CACHE_DIR = Path(os.getenv("TAILORA_OPENROUTER_CACHE", Path(__file__).parents[1] / ".cache" / "openrouter"))

SCHEMA = {
    "type": "object", "additionalProperties": False,
    "properties": {
        "garment_type": {"type": "string", "enum": ["shirt", "tshirt", "jacket", "dress", "unknown"]},
        "photo_style": {"type": "string", "enum": ["worn", "flat", "unknown"]},
        "fit": {"type": "string", "enum": ["slim", "regular", "oversized", "unknown"]},
        "confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "visible_landmarks": {"type": "array", "items": {"type": "object", "additionalProperties": False,
            "properties": {"name": {"type": "string"}, "x": {"type": "number"}, "y": {"type": "number"}},
            "required": ["name", "x", "y"]}},
        "quality_issues": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["garment_type", "photo_style", "fit", "confidence", "visible_landmarks", "quality_issues"],
}


def analyse_with_openrouter(frames, requested_type: str, requested_style: str) -> dict | None:
    key = os.getenv("OPENROUTER_API_KEY")
    if not key: return None
    cache_key = _cache_key(frames, requested_type, requested_style)
    cached = _read_cache(cache_key)
    if cached is not None:
        cached["cache_hit"] = True
        return cached
    content = [{"type": "text", "text": (
        "Analyse this garment for measurement extraction. Identify garment type, photo style, fit, "
        "and visible landmarks. Use these exact names where visible: left_shoulder, right_shoulder, "
        "left_armpit, right_armpit, left_elbow, right_elbow, left_cuff, right_cuff, left_hem, right_hem, "
        "collar_center. Landmark x/y values must be normalized 0..1. Never invent hidden landmarks. "
        f"User hints: type={requested_type}, style={requested_style}."
    )}]
    for frame in frames[:3]:
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            uri = "data:image/jpeg;base64," + base64.b64encode(encoded).decode()
            content.append({"type": "image_url", "image_url": {"url": uri}})
    payload = {
        "model": os.getenv("OPENROUTER_MODEL", "google/gemini-2.5-flash"),
        "messages": [{"role": "user", "content": content}],
        "temperature": 0,
        "response_format": {"type": "json_schema", "json_schema": {
            "name": "garment_analysis", "strict": True, "schema": SCHEMA}},
        "provider": {"require_parameters": True},
    }
    try:
        with httpx.Client(timeout=60) as client:
            response = client.post("https://openrouter.ai/api/v1/chat/completions", json=payload,
                headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json",
                         "HTTP-Referer": "https://github.com/miracle73/Tailora", "X-Title": "Tailora"})
            response.raise_for_status()
        result = json.loads(response.json()["choices"][0]["message"]["content"])
        result["model"] = response.json().get("model", payload["model"])
        _write_cache(cache_key, result)
        return result
    except (httpx.HTTPError, KeyError, ValueError, json.JSONDecodeError):
        return None


def _cache_key(frames, requested_type: str, requested_style: str) -> str:
    digest = hashlib.sha256()
    digest.update(requested_type.encode("utf-8"))
    digest.update(requested_style.encode("utf-8"))
    digest.update(os.getenv("OPENROUTER_MODEL", "google/gemini-2.5-flash").encode("utf-8"))
    for frame in frames[:3]:
        ok, encoded = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 82])
        if ok:
            digest.update(encoded.tobytes())
    return digest.hexdigest()


def _read_cache(cache_key: str) -> dict | None:
    path = CACHE_DIR / f"{cache_key}.json"
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None


def _write_cache(cache_key: str, result: dict) -> None:
    try:
        CACHE_DIR.mkdir(parents=True, exist_ok=True)
        (CACHE_DIR / f"{cache_key}.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    except OSError:
        pass
