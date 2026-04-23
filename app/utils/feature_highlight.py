"""Draw facial features with distinct colors and contour lines."""

from __future__ import annotations

from typing import Any

import cv2
from mediapipe.tasks.python.vision import drawing_utils as mp_draw

from app.utils.face_regions import connections_for_lips_split, region_draw_specs


def draw_feature_highlights(bgr: np.ndarray, landmarks: list[Any]) -> None:
    """Overlay eyes, eyebrows, nose, lips (upper/lower colors), face outline."""
    if not landmarks:
        return
    upper_lip_c, lower_lip_c = connections_for_lips_split(landmarks)
    specs = region_draw_specs()
    for _, conns, color in specs:
        mp_draw.draw_landmarks(
            bgr,
            landmarks,
            conns,
            landmark_drawing_spec=mp_draw.DrawingSpec(
                color=color, circle_radius=2, thickness=-1
            ),
            connection_drawing_spec=mp_draw.DrawingSpec(color=color, thickness=1),
        )
    # Upper / lower lips distinct colors
    ucol, lcol = (0, 100, 255), (0, 255, 80)
    mp_draw.draw_landmarks(
        bgr,
        landmarks,
        upper_lip_c,
        landmark_drawing_spec=mp_draw.DrawingSpec(
            color=ucol, circle_radius=2, thickness=-1
        ),
        connection_drawing_spec=mp_draw.DrawingSpec(color=ucol, thickness=2),
    )
    mp_draw.draw_landmarks(
        bgr,
        landmarks,
        lower_lip_c,
        landmark_drawing_spec=mp_draw.DrawingSpec(
            color=lcol, circle_radius=2, thickness=-1
        ),
        connection_drawing_spec=mp_draw.DrawingSpec(color=lcol, thickness=2),
    )


def draw_status_bar(
    bgr: np.ndarray,
    movement: dict[str, Any],
    *,
    hand_status: dict[str, Any] | None = None,
    y0: int = 24,
) -> None:
    lines: list[str] = []
    m = movement
    if m.get("blink"):
        lines.append("Blinking")
    if m.get("mouth_open"):
        lines.append("Mouth open")
    hd = m.get("head_direction", "center")
    if hd and hd != "center":
        lines.append(f"Head {hd.capitalize()}")

    hs = hand_status or {}
    hc = int(hs.get("count") or 0)
    if hc > 0:
        summ = (hs.get("summary") or "").strip()
        if summ:
            lines.append(f"Hands: {summ}")
        else:
            lines.append(f"Hands: {hc} visible")
        if hs.get("moving"):
            lines.append("Hands moving")

    if not lines:
        lines.append("Neutral")

    y = y0
    for line in lines:
        cv2.putText(
            bgr,
            line,
            (10, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 255, 0),
            2,
            cv2.LINE_AA,
        )
        y += 26
