"""Group MediaPipe Face Landmarker indices into semantic regions."""

from __future__ import annotations

from typing import Any

from mediapipe.tasks.python.vision import face_landmarker as fl

_FC = fl.FaceLandmarksConnections


def _indices_from_connections(connections: list) -> list[int]:
    s: set[int] = set()
    for c in connections:
        s.add(int(c.start))
        s.add(int(c.end))
    return sorted(s)


# Region → landmark indices (unique)
REGION_INDICES: dict[str, list[int]] = {
    "left_eye": _indices_from_connections(
        _FC.FACE_LANDMARKS_LEFT_EYE + _FC.FACE_LANDMARKS_LEFT_IRIS
    ),
    "right_eye": _indices_from_connections(
        _FC.FACE_LANDMARKS_RIGHT_EYE + _FC.FACE_LANDMARKS_RIGHT_IRIS
    ),
    "left_eyebrow": _indices_from_connections(_FC.FACE_LANDMARKS_LEFT_EYEBROW),
    "right_eyebrow": _indices_from_connections(_FC.FACE_LANDMARKS_RIGHT_EYEBROW),
    "nose": _indices_from_connections(_FC.FACE_LANDMARKS_NOSE),
    "lips": _indices_from_connections(_FC.FACE_LANDMARKS_LIPS),
    "face_outline": _indices_from_connections(_FC.FACE_LANDMARKS_FACE_OVAL),
}


def split_lip_indices_by_height(landmarks: list[Any]) -> tuple[list[int], list[int]]:
    """Split lip landmark indices into upper vs lower by median y."""
    lip_idx = REGION_INDICES["lips"]
    if not lip_idx:
        return [], []
    ys = [float(landmarks[i].y) for i in lip_idx]
    mid = sorted(ys)[len(ys) // 2]
    upper, lower = [], []
    for i in lip_idx:
        if float(landmarks[i].y) <= mid:
            upper.append(i)
        else:
            lower.append(i)
    return upper, lower


def connections_for_lips_split(landmarks: list[Any]) -> tuple[list, list]:
    """Split lip connections into upper / lower by connection midpoint y."""
    lip_idx = REGION_INDICES["lips"]
    if not lip_idx:
        return [], []
    ys = [float(landmarks[i].y) for i in lip_idx]
    mid = sorted(ys)[len(ys) // 2]
    upper_c, lower_c = [], []
    for c in _FC.FACE_LANDMARKS_LIPS:
        a, b = int(c.start), int(c.end)
        my = (float(landmarks[a].y) + float(landmarks[b].y)) * 0.5
        (upper_c if my <= mid else lower_c).append(c)
    return upper_c, lower_c


def extract_region_landmarks(
    landmarks: list[Any], indices: list[int]
) -> list[dict[str, float | int]]:
    out: list[dict[str, float | int]] = []
    for i in indices:
        lm = landmarks[i]
        out.append(
            {
                "index": i,
                "x": float(lm.x),
                "y": float(lm.y),
                "z": float(lm.z),
            }
        )
    return out


def grouped_landmarks_dict(landmarks: list[Any]) -> dict[str, Any]:
    """All predefined regions plus upper/lower lips."""
    upper_lip_idx, lower_lip_idx = split_lip_indices_by_height(landmarks)
    groups: dict[str, Any] = {}
    for name, idx in REGION_INDICES.items():
        if name == "lips":
            continue
        groups[name] = extract_region_landmarks(landmarks, idx)
    groups["lips"] = {
        "all": extract_region_landmarks(landmarks, REGION_INDICES["lips"]),
        "upper": extract_region_landmarks(landmarks, upper_lip_idx),
        "lower": extract_region_landmarks(landmarks, lower_lip_idx),
    }
    return groups


def region_draw_specs() -> list[tuple[str, list, tuple[int, int, int]]]:
    """Region id, connection list, BGR color for line drawing."""
    return [
        ("face_outline", list(_FC.FACE_LANDMARKS_FACE_OVAL), (60, 60, 60)),
        ("left_eyebrow", list(_FC.FACE_LANDMARKS_LEFT_EYEBROW), (200, 200, 50)),
        ("right_eyebrow", list(_FC.FACE_LANDMARKS_RIGHT_EYEBROW), (50, 200, 200)),
        ("nose", list(_FC.FACE_LANDMARKS_NOSE), (255, 120, 0)),
        ("left_eye", list(_FC.FACE_LANDMARKS_LEFT_EYE + _FC.FACE_LANDMARKS_LEFT_IRIS), (0, 140, 255)),
        ("right_eye", list(_FC.FACE_LANDMARKS_RIGHT_EYE + _FC.FACE_LANDMARKS_RIGHT_IRIS), (255, 80, 180)),
    ]


NOSE_TIP_INDEX = 1


def _centroid(lm: list[Any], indices: list[int]) -> dict[str, float]:
    if not indices:
        return {"x": 0.0, "y": 0.0, "z": 0.0}
    sx = sy = sz = 0.0
    for i in indices:
        a = lm[i]
        sx += float(a.x)
        sy += float(a.y)
        sz += float(a.z)
    n = float(len(indices))
    return {"x": sx / n, "y": sy / n, "z": sz / n}


def key_features_summary(landmarks: list[Any]) -> dict[str, Any]:
    """Compact coordinates for eyes, nose tip, lip center."""
    lip = REGION_INDICES["lips"]
    mc = _centroid(landmarks, lip) if lip else {"x": 0.5, "y": 0.5, "z": 0.0}
    nt = landmarks[NOSE_TIP_INDEX]
    return {
        "eyes": {
            "left": _centroid(landmarks, REGION_INDICES["left_eye"]),
            "right": _centroid(landmarks, REGION_INDICES["right_eye"]),
        },
        "nose": {
            "tip": {
                "x": float(nt.x),
                "y": float(nt.y),
                "z": float(nt.z),
            },
        },
        "lips": {
            "center": mc,
            "inner_vertical_span": float(
                ((landmarks[13].x - landmarks[14].x) ** 2 + (landmarks[13].y - landmarks[14].y) ** 2) ** 0.5
            )
            if len(landmarks) > 14
            else 0.0,
        },
    }

