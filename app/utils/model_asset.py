"""Locate or download the Face Landmarker `.task` model asset."""

from __future__ import annotations

import os
import urllib.request
from pathlib import Path

DEFAULT_MODEL_NAME = "face_landmarker.task"
MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)


def _project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def get_project_root() -> Path:
    """Project root directory (contains ``app/``, ``models/``, etc.)."""
    return _project_root()


def get_model_path() -> Path:
    env = os.environ.get("FACE_LANDMARKER_MODEL_PATH")
    if env:
        return Path(env).expanduser().resolve()
    return _project_root() / "models" / DEFAULT_MODEL_NAME


def ensure_model_file() -> Path:
    path = get_model_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.is_file():
        urllib.request.urlretrieve(MODEL_URL, path)
    return path
