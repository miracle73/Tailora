from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse
from pathlib import Path
import base64
import os
import secrets
from .agent import generate_pattern
from .models import PatternRequest, PatternResponse
from .vision import estimate

app = FastAPI(title="Core AI Pattern Engine", version="0.1.0")
WEB_DIR = Path(__file__).parent / "web"


@app.middleware("http")
async def private_beta_auth(request, call_next):
    password = os.getenv("BETA_PASSWORD")
    if not password or request.url.path == "/health":
        return await call_next(request)
    header = request.headers.get("Authorization", "")
    try:
        scheme, token = header.split(" ", 1)
        username, supplied = base64.b64decode(token).decode().split(":", 1)
    except (ValueError, UnicodeDecodeError):
        scheme, username, supplied = "", "", ""
    if scheme.lower() != "basic" or not secrets.compare_digest(username, "tailora") or not secrets.compare_digest(supplied, password):
        from fastapi.responses import Response
        return Response(status_code=401, headers={"WWW-Authenticate": 'Basic realm="Tailora private beta"'})
    return await call_next(request)


@app.get("/", include_in_schema=False)
def frontend():
    return FileResponse(WEB_DIR / "index.html")


@app.get("/app.css", include_in_schema=False)
def stylesheet():
    return FileResponse(WEB_DIR / "app.css", media_type="text/css")


@app.get("/app.js", include_in_schema=False)
def javascript():
    return FileResponse(WEB_DIR / "app.js", media_type="text/javascript")


@app.get("/estimator.css", include_in_schema=False)
def estimator_stylesheet():
    return FileResponse(WEB_DIR / "estimator.css", media_type="text/css")


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/api/estimate")
async def estimate_garment(
    files: list[UploadFile] = File(...),
    wearer_height_cm: float = Form(...),
    photo_style: str = Form("worn"),
    garment_type: str = Form("auto"),
    marker_size_cm: float | None = Form(None),
    allow_low_confidence: bool = Form(False),
):
    if not 1 <= len(files) <= 5:
        raise HTTPException(422, "Upload between 1 and 5 photos/videos")
    allowed = {"image/jpeg", "image/png", "image/webp", "video/mp4", "video/webm"}
    payloads = []
    for upload in files:
        if upload.content_type not in allowed:
            raise HTTPException(415, f"Unsupported file type: {upload.content_type}")
        data = await upload.read()
        if len(data) > 25 * 1024 * 1024:
            raise HTTPException(413, "Each upload must be 25 MB or smaller")
        payloads.append((data, upload.content_type))
    try:
        result = estimate(payloads, wearer_height_cm, photo_style, garment_type, marker_size_cm)
        foundation_confidence = (result.get("foundation_model") or {}).get("confidence", 1)
        confidence_score = result.get("measurement_confidence_score", result["quality_score"])
        if not allow_low_confidence and (
            result["quality_score"] < 40
            or foundation_confidence < .25
            or confidence_score < 35
            or result.get("landmark_quality", 100) < 25
        ):
            raise HTTPException(422, {"message": "Image confidence is too low", "warnings": result["warnings"]})
        return result
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc


@app.post("/patterns", response_model=PatternResponse)
def create_pattern(request: PatternRequest):
    try:
        return generate_pattern(request.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/patterns/preview", response_class=HTMLResponse)
def preview(request: PatternRequest):
    return generate_pattern(request.model_dump())["svg"]
