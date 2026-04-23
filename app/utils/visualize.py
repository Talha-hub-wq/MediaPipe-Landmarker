"""Draw Face Landmarker output on BGR images (OpenCV)."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from app.utils.face_mesh_connections import (
    FACEMESH_CONTOURS,
    FACEMESH_FACE_OVAL,
    FACEMESH_LEFT_EYE,
    FACEMESH_LEFT_EYEBROW,
    FACEMESH_LEFT_IRIS,
    FACEMESH_LIPS,
    FACEMESH_RIGHT_EYE,
    FACEMESH_RIGHT_EYEBROW,
    FACEMESH_RIGHT_IRIS,
    FACEMESH_TESSELATION,
)


def _draw_connections(
    bgr: np.ndarray,
    landmarks: Any,
    connections: frozenset,
    color: tuple[int, int, int],
    thickness: int,
) -> None:
    h, w = bgr.shape[:2]
    for a, b in connections:
        if a >= len(landmarks) or b >= len(landmarks):
            continue
        la, lb = landmarks[a], landmarks[b]
        pa = (int(la.x * w), int(la.y * h))
        pb = (int(lb.x * w), int(lb.y * h))
        cv2.line(bgr, pa, pb, color, thickness, lineType=cv2.LINE_AA)


def draw_face_landmarks(
    bgr: np.ndarray,
    landmarks: Any,
    *,
    draw_tesselation: bool = True,
    draw_iris: bool = True,
) -> np.ndarray:
    """Draw all 478 landmarks and standard connection sets on a BGR frame."""
    out = bgr.copy()
    w = out.shape[1]

    if draw_tesselation:
        _draw_connections(out, landmarks, FACEMESH_TESSELATION, (180, 180, 180), 1)
    _draw_connections(out, landmarks, FACEMESH_CONTOURS, (0, 200, 0), 1)
    _draw_connections(out, landmarks, FACEMESH_FACE_OVAL, (0, 255, 0), 1)
    _draw_connections(out, landmarks, FACEMESH_LIPS, (0, 0, 255), 1)
    _draw_connections(out, landmarks, FACEMESH_LEFT_EYEBROW, (200, 200, 0), 1)
    _draw_connections(out, landmarks, FACEMESH_RIGHT_EYEBROW, (200, 200, 0), 1)
    _draw_connections(out, landmarks, FACEMESH_LEFT_EYE, (255, 255, 0), 1)
    _draw_connections(out, landmarks, FACEMESH_RIGHT_EYE, (255, 255, 0), 1)
    if draw_iris:
        _draw_connections(out, landmarks, FACEMESH_LEFT_IRIS, (255, 128, 0), 1)
        _draw_connections(out, landmarks, FACEMESH_RIGHT_IRIS, (255, 128, 0), 1)

    for lm in landmarks:
        cx, cy = int(lm.x * w), int(lm.y * h)
        cv2.circle(out, (cx, cy), 1, (255, 255, 255), -1, lineType=cv2.LINE_AA)

    return out
