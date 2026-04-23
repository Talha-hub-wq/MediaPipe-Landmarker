"""Track hand visibility and movement for on-screen labels (matches face/head UX)."""

from __future__ import annotations

import math
from typing import Any


def _hand_side_name(hand_result: Any, index: int) -> str:
    if not hand_result.handedness or index >= len(hand_result.handedness):
        return f"Hand {index + 1}"
    cats = hand_result.handedness[index]
    if not cats:
        return f"Hand {index + 1}"
    name = (cats[0].category_name or "").strip()
    return name if name else f"Hand {index + 1}"


def _centroid_norm(lm_list: list[Any]) -> tuple[float, float]:
    n = len(lm_list)
    if n == 0:
        return 0.5, 0.5
    sx = sum(float(p.x) for p in lm_list)
    sy = sum(float(p.y) for p in lm_list)
    f = float(n)
    return sx / f, sy / f


class HandActivityTracker:
    """
    Per-frame: which hands are visible; movement vs previous frame (wrist/centroid shift).
    Keys stable by MediaPipe handedness label (Left / Right).
    """

    def __init__(self, move_threshold: float = 0.014) -> None:
        self._move_threshold = move_threshold
        self._prev: dict[str, tuple[float, float]] = {}

    def update(self, hand_result: Any) -> dict[str, Any]:
        out: dict[str, Any] = {
            "count": 0,
            "sides": [],
            "moving": False,
            "summary": "",
        }
        if not hand_result or not getattr(hand_result, "hand_landmarks", None):
            self._prev.clear()
            return out

        lands = hand_result.hand_landmarks
        out["count"] = len(lands)
        sides: list[str] = []
        moved_any = False
        new_prev: dict[str, tuple[float, float]] = {}

        for i, hl in enumerate(lands):
            side = _hand_side_name(hand_result, i)
            sides.append(side)
            cx, cy = _centroid_norm(hl)
            key = side.lower().replace(" ", "_")
            if key in self._prev:
                px, py = self._prev[key]
                d = math.hypot(cx - px, cy - py)
                if d > self._move_threshold:
                    moved_any = True
            new_prev[key] = (cx, cy)

        self._prev = new_prev
        out["sides"] = sides
        out["moving"] = moved_any
        out["summary"] = ", ".join(sides) if sides else ""

        return out
