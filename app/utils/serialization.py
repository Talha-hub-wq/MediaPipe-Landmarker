"""Serialize MediaPipe FaceLandmarker results to JSON-friendly structures."""

from __future__ import annotations

from typing import Any

from app.analysis.facial_states import FacialMotionTracker, infer_static_states
from app.utils.face_regions import grouped_landmarks_dict, key_features_summary


def _landmark_to_dict(lm: Any) -> dict[str, float]:
    return {"x": float(lm.x), "y": float(lm.y), "z": float(lm.z)}


def _serialize_blendshapes(categories: list[Any] | None) -> list[dict[str, Any]] | None:
    if not categories:
        return None
    out: list[dict[str, Any]] = []
    for c in categories:
        score = float(c.score) if getattr(c, "score", None) is not None else 0.0
        name = getattr(c, "category_name", None) or getattr(c, "display_name", None)
        out.append({"name": str(name) if name is not None else "", "score": score})
    return out


def face_landmarker_result_to_payload(
    result: Any,
    *,
    include_blendshapes: bool,
    include_features: bool = True,
    motion_tracker: FacialMotionTracker | None = None,
) -> dict[str, Any]:
    faces: list[dict[str, Any]] = []
    if not result.face_landmarks:
        out: dict[str, Any] = {
            "success": True,
            "face_count": 0,
            "faces": [],
        }
        if include_features:
            out["eyes"] = {}
            out["nose"] = {}
            out["lips"] = {}
            out["movement"] = {
                "blink": False,
                "mouth_open": False,
                "head_direction": "center",
            }
        return out

    blend_per_face = result.face_blendshapes if include_blendshapes else None

    for i, landmark_list in enumerate(result.face_landmarks):
        lms = [_landmark_to_dict(lm) for lm in landmark_list]
        face_obj: dict[str, Any] = {
            "landmark_count": len(lms),
            "landmarks": lms,
        }
        if include_blendshapes and blend_per_face is not None and i < len(blend_per_face):
            face_obj["blendshapes"] = _serialize_blendshapes(blend_per_face[i])

        blend_row = (
            blend_per_face[i]
            if blend_per_face is not None and i < len(blend_per_face)
            else None
        )
        if include_features:
            face_obj["grouped_landmarks"] = grouped_landmarks_dict(landmark_list)
            kf = key_features_summary(landmark_list)
            face_obj["key_features"] = kf
            if motion_tracker is not None and i == 0:
                face_obj["movement"] = motion_tracker.update(landmark_list, blend_row)
            else:
                face_obj["movement"] = infer_static_states(landmark_list, blend_row)
        faces.append(face_obj)

    payload: dict[str, Any] = {
        "success": True,
        "face_count": len(faces),
        "faces": faces,
    }

    if include_features and faces:
        kf = key_features_summary(result.face_landmarks[0])
        mv = faces[0].get("movement", {})
        payload["eyes"] = kf["eyes"]
        payload["nose"] = kf["nose"]
        payload["lips"] = kf["lips"]
        payload["movement"] = {
            "blink": bool(mv.get("blink")),
            "mouth_open": bool(mv.get("mouth_open")),
            "head_direction": str(mv.get("head_direction", "center")),
        }

    return payload
