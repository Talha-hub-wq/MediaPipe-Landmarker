"""Face Landmarker wrappers for IMAGE and VIDEO running modes."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

import cv2
import mediapipe as mp
import numpy as np

from app.utils.model_asset import ensure_model_file

BaseOptions = mp.tasks.BaseOptions
FaceLandmarker = mp.tasks.vision.FaceLandmarker
FaceLandmarkerOptions = mp.tasks.vision.FaceLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def _bgr_to_mp_image(bgr: np.ndarray) -> mp.Image:
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)


@dataclass
class FaceLandmarkerService:
    """Singleton-style service for IMAGE mode (REST / uploads)."""

    _lock: threading.Lock = threading.Lock()
    _landmarker: FaceLandmarker | None = None
    _model_path: str | None = None

    def _ensure(self) -> None:
        if self._landmarker is not None:
            return
        path = str(ensure_model_file())
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=path),
            running_mode=VisionRunningMode.IMAGE,
            num_faces=4,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)
        self._model_path = path

    def detect_bgr(self, bgr: np.ndarray) -> Any:
        with self._lock:
            self._ensure()
            assert self._landmarker is not None
            mp_image = _bgr_to_mp_image(bgr)
            return self._landmarker.detect(mp_image)

    def close(self) -> None:
        with self._lock:
            if self._landmarker is not None:
                self._landmarker.close()
                self._landmarker = None


class VideoLandmarkerSession:
    """Per-stream VIDEO mode landmarker (WebSocket / tracked video)."""

    def __init__(self) -> None:
        path = str(ensure_model_file())
        options = FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=path),
            running_mode=VisionRunningMode.VIDEO,
            num_faces=1,
            min_face_detection_confidence=0.5,
            min_face_presence_confidence=0.5,
            min_tracking_confidence=0.5,
            output_face_blendshapes=True,
            output_facial_transformation_matrixes=False,
        )
        self._landmarker = FaceLandmarker.create_from_options(options)
        self._ts_ms = 0

    def detect_bgr(
        self,
        bgr: np.ndarray,
        delta_ms: int = 33,
        *,
        ts_ms: int | None = None,
    ) -> Any:
        if ts_ms is not None:
            self._ts_ms = int(ts_ms)
        else:
            self._ts_ms += int(delta_ms)
        mp_image = _bgr_to_mp_image(bgr)
        return self._landmarker.detect_for_video(mp_image, self._ts_ms)

    def close(self) -> None:
        self._landmarker.close()
