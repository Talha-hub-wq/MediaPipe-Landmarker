"""Facial movement / expression inference from landmarks and blendshapes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from app.utils.face_regions import NOSE_TIP_INDEX, REGION_INDICES

# EAR-style ratios (geometry) — indices match MediaPipe face mesh
_LEFT_EAR_VERT = ((385, 380), (386, 374), (387, 373))
_RIGHT_EAR_VERT = ((155, 145), (158, 153), (159, 144))
_LEFT_EAR_H = (362, 263)
_RIGHT_EAR_H = (133, 33)


def _dist(lm: list[Any], i: int, j: int) -> float:
    a, b = lm[i], lm[j]
    return float(((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5)


def _ear_left(lm: list[Any]) -> float:
    v = sum(_dist(lm, a, b) for a, b in _LEFT_EAR_VERT) / 3.0
    h = _dist(lm, _LEFT_EAR_H[0], _LEFT_EAR_H[1])
    return v / (h + 1e-8)


def _ear_right(lm: list[Any]) -> float:
    v = sum(_dist(lm, a, b) for a, b in _RIGHT_EAR_VERT) / 3.0
    h = _dist(lm, _RIGHT_EAR_H[0], _RIGHT_EAR_H[1])
    return v / (h + 1e-8)


def _mouth_inner_distance(lm: list[Any]) -> float:
    return _dist(lm, 13, 14)


def _face_centroid(lm: list[Any]) -> tuple[float, float]:
    idx = REGION_INDICES["face_outline"]
    if not idx:
        return 0.5, 0.5
    sx = sum(float(lm[i].x) for i in idx)
    sy = sum(float(lm[i].y) for i in idx)
    n = float(len(idx))
    return sx / n, sy / n


def _blend_map(categories: list[Any] | None) -> dict[str, float]:
    if not categories:
        return {}
    out: dict[str, float] = {}
    for c in categories:
        name = (getattr(c, "category_name", None) or "").strip()
        key = "".join(ch for ch in name.lower() if ch.isalnum())
        out[key] = float(c.score or 0.0)
    return out


def head_direction_from_pose(lm: list[Any], *, threshold: float = 0.028) -> str:
    cx, cy = _face_centroid(lm)
    n = lm[NOSE_TIP_INDEX]
    dx = float(n.x) - cx
    dy = float(n.y) - cy
    ax, ay = abs(dx), abs(dy)
    if ax > ay and ax > threshold:
        return "right" if dx > 0 else "left"
    if ay > threshold:
        return "down" if dy > 0 else "up"
    return "center"


def infer_static_states(
    landmarks: list[Any],
    blendshapes: list[Any] | None,
    *,
    mouth_open_thresh: float = 0.018,
) -> dict[str, Any]:
    """Single-frame states (REST). Blendshapes preferred; geometry as fallback."""
    bs = _blend_map(blendshapes)
    blink_l = bs.get("eyeblinkleft", 0.0) > 0.42
    blink_r = bs.get("eyeblinkright", 0.0) > 0.42
    jaw = bs.get("jawopen", 0.0)
    geom_open = _mouth_inner_distance(landmarks) > mouth_open_thresh
    mouth_open = jaw > 0.32 or geom_open

    if not blendshapes:
        el, er = _ear_left(landmarks), _ear_right(landmarks)
        blink_l = blink_l or el < 0.19
        blink_r = blink_r or er < 0.19
        mouth_open = geom_open or _mouth_inner_distance(landmarks) > mouth_open_thresh * 1.12

    hd = head_direction_from_pose(landmarks)
    return {
        "blink": bool(blink_l or blink_r),
        "blink_left": bool(blink_l),
        "blink_right": bool(blink_r),
        "mouth_open": bool(mouth_open),
        "head_direction": hd,
    }


@dataclass
class FacialMotionTracker:
    """Temporal smoothing for video / WebSocket."""

    ear_baseline_alpha: float = 0.06
    blink_drop_ratio: float = 0.58
    mouth_thresh: float = 0.018

    def __post_init__(self) -> None:
        self._base_l: float | None = None
        self._base_r: float | None = None

    def update(
        self,
        landmarks: list[Any],
        blendshapes: list[Any] | None,
    ) -> dict[str, Any]:
        bs = _blend_map(blendshapes)
        el = _ear_left(landmarks)
        er = _ear_right(landmarks)

        if self._base_l is None:
            self._base_l, self._base_r = el, er
        else:
            if el > (self._base_l or 0.2) * 0.9:
                self._base_l = (1 - self.ear_baseline_alpha) * float(
                    self._base_l
                ) + self.ear_baseline_alpha * el
            if er > (self._base_r or 0.2) * 0.9:
                self._base_r = (1 - self.ear_baseline_alpha) * float(
                    self._base_r
                ) + self.ear_baseline_alpha * er

        th_l = (self._base_l or 0.25) * self.blink_drop_ratio
        th_r = (self._base_r or 0.25) * self.blink_drop_ratio
        bl_bs = bs.get("eyeblinkleft", 0.0) > 0.3
        br_bs = bs.get("eyeblinkright", 0.0) > 0.3
        eye_closed_l = bl_bs or el < th_l
        eye_closed_r = br_bs or er < th_r
        blink = bool(eye_closed_l or eye_closed_r)

        jaw = bs.get("jawopen", 0.0)
        mouth_open = jaw > 0.3 or _mouth_inner_distance(landmarks) > self.mouth_thresh
        hd = head_direction_from_pose(landmarks)

        return {
            "blink": blink,
            "blink_left": bool(eye_closed_l),
            "blink_right": bool(eye_closed_r),
            "mouth_open": bool(mouth_open),
            "head_direction": hd,
        }
