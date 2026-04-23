"""REST API on port 8000 — image upload and landmark JSON."""

from __future__ import annotations

import base64
from contextlib import asynccontextmanager

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles

from app.services.face_service import FaceLandmarkerService
from app.utils.model_asset import ensure_model_file
from app.analysis.facial_states import infer_static_states
from app.utils.feature_highlight import draw_feature_highlights, draw_status_bar
from app.utils.serialization import face_landmarker_result_to_payload
from app.utils.visualize import draw_face_landmarks


@asynccontextmanager
async def _lifespan(app: FastAPI):
    ensure_model_file()
    yield


app = FastAPI(title="Face Landmarker REST", version="1.0.0", lifespan=_lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

_face_service = FaceLandmarkerService()

_STATIC_DIR = __import__("pathlib").Path(__file__).resolve().parents[2] / "static"
if _STATIC_DIR.is_dir():
    app.mount("/static", StaticFiles(directory=str(_STATIC_DIR)), name="static")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/", response_class=HTMLResponse)
def root() -> str:
    return """
    <html><head><title>Face Landmarker API</title></head>
    <body>
      <h1>Face Landmarker REST (port 8000)</h1>
      <p><code>POST /detect-face</code> — multipart image upload</p>
      <p><a href="/demo">Browser webcam demo (uses WebSocket on port 8001)</a></p>
      <p><code>GET /health</code></p>
    </body></html>
    """


@app.get("/demo", response_class=HTMLResponse)
def demo_page() -> str:
    demo = _STATIC_DIR / "demo.html"
    if demo.is_file():
        return demo.read_text(encoding="utf-8")
    return "<p>demo.html not found under static/</p>"


@app.post("/detect-face")
async def detect_face(
    file: UploadFile = File(..., description="Image file (JPEG/PNG/WebP, etc.)"),
    return_annotated_image: bool = Query(
        False,
        description="If true, include base64 PNG with landmarks drawn.",
    ),
    include_blendshapes: bool = Query(
        True,
        description="Include per-landmark blendshape scores when available.",
    ),
    include_features: bool = Query(
        True,
        description="Include grouped landmarks, key features, and movement states.",
    ),
) -> JSONResponse:
    data = await file.read()
    if not data:
        raise HTTPException(status_code=400, detail="Empty file.")

    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if bgr is None:
        raise HTTPException(status_code=400, detail="Could not decode image.")

    result = _face_service.detect_bgr(bgr)
    payload = face_landmarker_result_to_payload(
        result,
        include_blendshapes=include_blendshapes,
        include_features=include_features,
    )

    if return_annotated_image and payload["face_count"] > 0:
        ann = bgr.copy()
        for fi, lm_list in enumerate(result.face_landmarks):
            blend = (
                result.face_blendshapes[fi]
                if result.face_blendshapes and fi < len(result.face_blendshapes)
                else None
            )
            if include_features:
                draw_feature_highlights(ann, lm_list)
                if fi == 0:
                    draw_status_bar(ann, infer_static_states(lm_list, blend))
            else:
                ann = draw_face_landmarks(ann, lm_list)
        ok, buf = cv2.imencode(".png", ann)
        if ok:
            payload["annotated_image_base64"] = base64.b64encode(buf.tobytes()).decode(
                "ascii"
            )
            payload["annotated_image_mime"] = "image/png"

    return JSONResponse(content=payload)
