"""Download paths for MediaPipe Tasks `.task` / `.tflite` assets."""

from __future__ import annotations

import urllib.request
from pathlib import Path

from app.utils.model_asset import get_project_root

# (filename, url)
TASK_MODELS: dict[str, tuple[str, str]] = {
    "blaze_face_short_range": (
        "blaze_face_short_range.tflite",
        "https://storage.googleapis.com/mediapipe-models/face_detector/"
        "blaze_face_short_range/float16/latest/blaze_face_short_range.tflite",
    ),
    "pose_landmarker_lite": (
        "pose_landmarker_lite.task",
        "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
        "pose_landmarker_lite/float16/latest/pose_landmarker_lite.task",
    ),
    "hand_landmarker": (
        "hand_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
        "hand_landmarker/float16/latest/hand_landmarker.task",
    ),
    "holistic_landmarker": (
        "holistic_landmarker.task",
        "https://storage.googleapis.com/mediapipe-models/holistic_landmarker/"
        "holistic_landmarker/float16/latest/holistic_landmarker.task",
    ),
}


def models_dir() -> Path:
    return get_project_root() / "models"


def ensure_task_model(model_key: str) -> Path:
    """Ensure a model file exists under ``models/`` and return its path."""
    if model_key == "face_landmarker":
        from app.utils.model_asset import ensure_model_file

        return ensure_model_file()

    if model_key not in TASK_MODELS:
        raise KeyError(f"Unknown model key: {model_key}. Choose from {sorted(TASK_MODELS)} or face_landmarker")

    name, url = TASK_MODELS[model_key]
    path = models_dir() / name
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        urllib.request.urlretrieve(url, path)
    return path
