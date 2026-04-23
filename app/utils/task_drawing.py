"""Draw MediaPipe Tasks vision results — red joints + green bones (Holistic-style)."""

from __future__ import annotations

import numpy as np
from mediapipe.tasks.python.vision import drawing_utils as mp_draw
from mediapipe.tasks.python.vision import face_landmarker as fl
from mediapipe.tasks.python.vision import hand_landmarker as hl
from mediapipe.tasks.python.vision import pose_landmarker as pl

# BGR — matches common MediaPipe Holistic / tutorial overlays: red points, green lines
LANDMARK_COLOR: tuple[int, int, int] = (0, 0, 255)
CONNECTION_COLOR: tuple[int, int, int] = (0, 255, 0)


def _filter_connections(connections: list, num_landmarks: int) -> list:
    out = []
    for c in connections:
        if c.start < num_landmarks and c.end < num_landmarks:
            out.append(c)
    return out


def draw_face_mesh_connections(
    bgr: np.ndarray,
    landmarks: list,
    *,
    use_tesselation: bool = True,
) -> None:
    if not landmarks:
        return
    n = len(landmarks)
    if use_tesselation:
        conns = _filter_connections(
            fl.FaceLandmarksConnections.FACE_LANDMARKS_TESSELATION, n
        )
    else:
        conns = _filter_connections(
            fl.FaceLandmarksConnections.FACE_LANDMARKS_CONTOURS, n
        )
    mp_draw.draw_landmarks(
        bgr,
        landmarks,
        conns,
        landmark_drawing_spec=mp_draw.DrawingSpec(
            color=LANDMARK_COLOR, circle_radius=2, thickness=-1
        ),
        connection_drawing_spec=mp_draw.DrawingSpec(
            color=CONNECTION_COLOR, thickness=1
        ),
    )


def draw_pose(bgr: np.ndarray, landmarks: list) -> None:
    if not landmarks:
        return
    mp_draw.draw_landmarks(
        bgr,
        landmarks,
        pl.PoseLandmarksConnections.POSE_LANDMARKS,
        landmark_drawing_spec=mp_draw.DrawingSpec(
            color=LANDMARK_COLOR, circle_radius=3, thickness=-1
        ),
        connection_drawing_spec=mp_draw.DrawingSpec(
            color=CONNECTION_COLOR, thickness=2
        ),
    )


def draw_single_hand(
    bgr: np.ndarray,
    landmarks: list,
    *,
    landmark_color: tuple[int, int, int] | None = None,
    connection_color: tuple[int, int, int] | None = None,
) -> None:
    if not landmarks:
        return
    lc = landmark_color if landmark_color is not None else LANDMARK_COLOR
    cc = connection_color if connection_color is not None else CONNECTION_COLOR
    mp_draw.draw_landmarks(
        bgr,
        landmarks,
        hl.HandLandmarksConnections.HAND_CONNECTIONS,
        landmark_drawing_spec=mp_draw.DrawingSpec(color=lc, circle_radius=2, thickness=-1),
        connection_drawing_spec=mp_draw.DrawingSpec(color=cc, thickness=2),
    )


def draw_hands_from_result(bgr: np.ndarray, hand_result) -> None:
    """Draw all hands from ``HandLandmarkerResult`` (same red/green style for each hand)."""
    if not hand_result.hand_landmarks:
        return
    for lm in hand_result.hand_landmarks:
        draw_single_hand(bgr, lm)
