from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse
from pathlib import Path
from .agent import generate_pattern
from .models import PatternRequest, PatternResponse

app = FastAPI(title="Core AI Pattern Engine", version="0.1.0")
WEB_DIR = Path(__file__).parent / "web"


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


@app.post("/patterns", response_model=PatternResponse)
def create_pattern(request: PatternRequest):
    try:
        return generate_pattern(request.model_dump())
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc


@app.post("/patterns/preview", response_class=HTMLResponse)
def preview(request: PatternRequest):
    return generate_pattern(request.model_dump())["svg"]
