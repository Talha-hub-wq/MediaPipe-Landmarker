"""WebSocket server on port 8001 — real-time landmark JSON streaming."""

from __future__ import annotations

import json
from contextlib import asynccontextmanager
from typing import Any

import cv2
import numpy as np
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.middleware.cors import CORSMiddleware

from app.analysis.facial_states import FacialMotionTracker
from app.services.face_service import VideoLandmarkerSession
from app.utils.model_asset import ensure_model_file
from app.utils.serialization import face_landmarker_result_to_payload


@asynccontextmanager
async def _lifespan(app: FastAPI):
    ensure_model_file()
    yield


app = FastAPI(title="Face Landmarker WebSocket", version="1.0.0", lifespan=_lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.websocket("/stream")
async def stream_landmarks(websocket: WebSocket) -> None:
    """
    Real-time landmarks (VIDEO mode, tracked).

    Binary messages: raw JPEG bytes from a frame (e.g. canvas or OpenCV imencode).

    Text messages: JSON ``{"type": "ping"}`` → ``{"type": "pong"}``.
    """
    await websocket.accept()
    session: VideoLandmarkerSession | None = None
    tracker = FacialMotionTracker()
    try:
        session = VideoLandmarkerSession()
        while True:
            msg = await websocket.receive()
            mtype = msg.get("type")
            if mtype == "websocket.disconnect":
                break
            if mtype != "websocket.receive":
                continue

            text = msg.get("text")
            if text is not None:
                try:
                    data = json.loads(text)
                except json.JSONDecodeError:
                    await websocket.send_text(
                        json.dumps({"success": False, "error": "invalid_json"})
                    )
                    continue
                if data.get("type") == "ping":
                    await websocket.send_text(json.dumps({"type": "pong"}))
                continue

            frame_bytes = msg.get("bytes")
            if frame_bytes is None:
                continue

            bgr = _decode_jpeg_bytes(frame_bytes)
            if bgr is None:
                await websocket.send_text(
                    json.dumps(
                        {
                            "success": False,
                            "error": "invalid_jpeg",
                            "face_count": 0,
                            "faces": [],
                        }
                    )
                )
                continue

            assert session is not None
            result = session.detect_bgr(bgr)
            payload = face_landmarker_result_to_payload(
                result,
                include_blendshapes=True,
                include_features=True,
                motion_tracker=tracker,
            )
            payload["frame"] = {
                "width": int(bgr.shape[1]),
                "height": int(bgr.shape[0]),
            }
            await websocket.send_text(json.dumps(payload))
    except WebSocketDisconnect:
        pass
    finally:
        if session is not None:
            session.close()


def _decode_jpeg_bytes(data: bytes) -> np.ndarray | None:
    arr = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    return bgr


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "websocket"}


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "Face Landmarker WebSocket",
        "endpoints": {"websocket": "/stream"},
    }
